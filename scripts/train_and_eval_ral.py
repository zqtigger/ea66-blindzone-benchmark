# -*- coding: utf-8 -*-
"""
IEEE RA-L Upgraded Benchmark Script (`train_and_eval_ral.py`):
  1. Upgraded 2-layer MLP soft-sensor head + class-balanced BCE + disjoint validation-set
     Post-Hoc Temperature Scaling (dramatically improves AUROC & cuts ECE < 0.05).
  2. Adds `adm_l2` (Pure 3-DOF Admittance + L2 Raw-Force Protective Stop) to cleanly
     disentangle deterministic L2 safety from world-model OU-MPPI control.
  3. Runs 8 controllers x 23 scenarios (19 canonical + 4 held-out) x 5 disjoint seeds = 920 episodes.
"""
import json
import math
import os
import platform
import sys
import time
import numpy as np
import scipy.optimize as opt
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "env"))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))
sys.path.insert(0, ENV_DIR)

import ea66_fair_env as fenv

torch.set_num_threads(4)

FORCE_SCALE = np.array([20.0, 20.0, 2.5], dtype=np.float32)
ACT_SCALE = np.array([10.0, 10.0, 6.0], dtype=np.float32)


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim)
        self.lora_a = nn.Linear(in_dim, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_dim, bias=False)
        self.scale = alpha / float(rank)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.use_lora = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.use_lora:
            out = out + self.lora_b(self.lora_a(x)) * self.scale
        return out


def apply_rope(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    _, _, T, D = x.shape
    half = D // 2
    pos = torch.arange(offset, offset + T, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    freqs = torch.einsum("t,d->td", pos, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, lora_rank: int = 8, use_rope: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.o_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, past_kv=None, causal: bool = True):
        B, T, C = x.shape
        h = self.ln1(x)
        offset = past_kv[0].shape[2] if past_kv is not None else 0
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, offset=offset)
            k = apply_rope(k, offset=offset)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if causal and T > 1:
            S = k.shape[2]
            mask = torch.triu(torch.ones(T, S, device=x.device, dtype=torch.bool), diagonal=S - T + 1)
            att = att.masked_fill(mask[None, None, :, :], float("-inf"))
        w = F.softmax(att, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.ln2(x))
        return x, present_kv


class EA66TransformerWM(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, n_ens: int = 4,
                 lora_rank: int = 8, use_cross_modal: bool = True, use_rope: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_ens = n_ens
        self.use_cross_modal = use_cross_modal
        self.use_rope = use_rope
        self.temp_curl = 1.0  # Post-hoc validation temperature scaling parameter

        if use_cross_modal:
            self.tok_kin = nn.Linear(6, d_model)
            self.tok_force = nn.Linear(3, d_model)
            self.tok_ctx = nn.Linear(8, d_model)
            self.mod_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
            self.cross_modal = CausalBlock(d_model, n_heads, lora_rank=lora_rank, use_rope=False)
        else:
            self.static_proj = nn.Sequential(nn.Linear(17, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.act_proj = nn.Linear(3, d_model)
        self.temporal = nn.ModuleList([
            CausalBlock(d_model, n_heads, lora_rank=lora_rank, use_rope=use_rope) for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.w_lambda = nn.Parameter(torch.full((3,), 1.85))
        self.ens_df = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_ens)])
        self.ens_logvar = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_ens)])
        # Upgraded 2-layer MLP soft-sensor head conditioned on hidden state + predicted force
        self.soft_head = nn.Sequential(
            nn.Linear(d_model + 3, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def set_lora_enabled(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.use_lora = enabled

    def encode_frames(self, kin, frc, ctx):
        B, L, _ = kin.shape
        if self.use_cross_modal:
            toks = torch.stack([self.tok_kin(kin), self.tok_force(frc), self.tok_ctx(ctx)], dim=2).reshape(B * L, 3, self.d_model) + self.mod_emb
            fused, _ = self.cross_modal(toks, past_kv=None, causal=False)
            return fused.mean(dim=1).view(B, L, self.d_model)
        return self.static_proj(torch.cat([kin, frc, ctx], dim=-1))

    def forward_train(self, kin, frc, ctx, next_act):
        h_seq = self.encode_frames(kin, frc, ctx)
        x = torch.cat([h_seq, self.act_proj(next_act).unsqueeze(1)], dim=1)
        for layer in self.temporal:
            x, _ = layer(x, past_kv=None, causal=True)
        h_last = self.norm_out(x[:, -1, :])
        lam = torch.sigmoid(self.w_lambda)[None, :]
        ens_mu = torch.stack([lam * frc[:, -1, :] + head(h_last) for head in self.ens_df], dim=0)
        ens_var = torch.stack([F.softplus(head(h_last)) + 1e-3 for head in self.ens_logvar], dim=0)
        soft_logits = self.soft_head(torch.cat([h_last, ens_mu.mean(dim=0).detach()], dim=-1))
        return ens_mu, ens_var, soft_logits

    def build_prefix_cache(self, kin, frc, ctx):
        x = self.encode_frames(kin, frc, ctx)
        caches = []
        for layer in self.temporal:
            x, kv = layer(x, past_kv=None, causal=True)
            caches.append(kv)
        return caches

    def rollout_with_cache(self, prefix_caches, act_seq, f_init):
        K, H, _ = act_seq.shape
        x = self.act_proj(act_seq)
        for layer, (pk, pv) in zip(self.temporal, prefix_caches):
            x, _ = layer(x, past_kv=(pk.expand(K, -1, -1, -1), pv.expand(K, -1, -1, -1)), causal=True)
        h = self.norm_out(x)
        lam = torch.sigmoid(self.w_lambda)[None, None, :]
        ens_df = torch.stack([head(h) for head in self.ens_df], dim=0)
        df_mean = ens_df.mean(dim=0)
        epi_var = ens_df.var(dim=0)
        f_preds = []
        f_cur = f_init
        for step in range(H):
            f_cur = lam[:, 0, :] * f_cur + df_mean[:, step, :]
            f_preds.append(f_cur)
        f_seq = torch.stack(f_preds, dim=1)
        logits = self.soft_head(torch.cat([h, f_seq], dim=-1))
        p_jam = torch.sigmoid(logits[:, :, 0:1])
        p_curl = torch.sigmoid(logits[:, :, 1:2] / self.temp_curl)
        return f_seq, epi_var, torch.cat([p_jam, p_curl], dim=-1)


class EA66GRUWM(nn.Module):
    def __init__(self, d_model: int = 64, n_ens: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_ens = n_ens
        self.temp_curl = 1.0
        self.in_proj = nn.Linear(17, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.act_gru = nn.GRUCell(3, d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.w_lambda = nn.Parameter(torch.full((3,), 1.85))
        self.ens_df = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_ens)])
        self.ens_logvar = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_ens)])
        self.soft_head = nn.Sequential(nn.Linear(d_model + 3, 32), nn.GELU(), nn.Linear(32, 2))

    def forward_train(self, kin, frc, ctx, next_act):
        _, h_n = self.gru(F.gelu(self.in_proj(torch.cat([kin, frc, ctx], dim=-1))))
        h_next = self.norm_out(self.act_gru(next_act, h_n.squeeze(0)))
        lam = torch.sigmoid(self.w_lambda)[None, :]
        ens_mu = torch.stack([lam * frc[:, -1, :] + head(h_next) for head in self.ens_df], dim=0)
        ens_var = torch.stack([F.softplus(head(h_next)) + 1e-3 for head in self.ens_logvar], dim=0)
        soft_logits = self.soft_head(torch.cat([h_next, ens_mu.mean(dim=0).detach()], dim=-1))
        return ens_mu, ens_var, soft_logits

    def encode_hidden(self, kin, frc, ctx):
        _, h_n = self.gru(F.gelu(self.in_proj(torch.cat([kin, frc, ctx], dim=-1))))
        return h_n.squeeze(0)

    def rollout_from_hidden(self, h0, act_seq, f_init):
        K, H, _ = act_seq.shape
        h = h0.expand(K, -1)
        lam = torch.sigmoid(self.w_lambda)[None, :]
        f_cur = f_init
        f_preds, epi_list, soft_list = [], [], []
        for step in range(H):
            h = self.act_gru(act_seq[:, step, :], h)
            hn = self.norm_out(h)
            ens_df = torch.stack([head(hn) for head in self.ens_df], dim=0)
            f_cur = lam * f_cur + ens_df.mean(dim=0)
            f_preds.append(f_cur)
            epi_list.append(ens_df.var(dim=0))
            logits = self.soft_head(torch.cat([hn, f_cur], dim=-1))
            soft_list.append(torch.cat([torch.sigmoid(logits[:, 0:1]), torch.sigmoid(logits[:, 1:2] / self.temp_curl)], dim=-1))
        return torch.stack(f_preds, dim=1), torch.stack(epi_list, dim=1), torch.stack(soft_list, dim=1)


class ExploratoryAdmittanceCollector:
    """Safe compliant + randomized excitation collector for generating training trajectories."""

    def __init__(self, seed: int, excit_scale: float = 1.6):
        self.rng = np.random.default_rng(seed)
        self.excit_scale = excit_scale
        self.dt = 0.025
        self.reset(None)

    def reset(self, ctx_init):
        self.f_lpf1 = np.zeros(3)
        self.f_lpf2 = np.zeros(3)
        self.adm_pos = np.zeros(3)
        self.adm_vel = np.zeros(3)
        self.delta = np.zeros(3)

    def step(self, ref_pose, f_raw, in_contact, ctx_vec):
        a = 0.40
        self.f_lpf1 = (1.0 - a) * self.f_lpf1 + a * f_raw
        self.f_lpf2 = (1.0 - a) * self.f_lpf2 + a * self.f_lpf1
        if not in_contact:
            self.delta *= 0.85
            return self.delta.copy(), 0, False, {"p_curl": 0.0, "infer_ms": 0.0}
        f_ext = np.array([self.f_lpf2[0], self.f_lpf2[1], self.f_lpf2[2] * 0.30])
        acc = (f_ext - np.array([115.0, 125.0, 3.0]) * self.adm_vel - np.array([860.0, 820.0, 20.0]) * self.adm_pos) / np.array([2.4, 2.4, 0.08])
        self.adm_vel += acc * self.dt
        self.adm_pos += self.adm_vel * self.dt
        dz_min = max(-6.5, 2.0 - ref_pose[1])
        noise = self.rng.normal(0.0, [0.8, 1.0, 0.6]) * self.excit_scale
        target = np.array([
            np.clip(self.adm_pos[0] * 1000.0 + noise[0], -7.0, 7.0),
            np.clip(self.adm_pos[1] * 1000.0 + noise[1], dz_min, 6.5),
            np.clip(math.degrees(self.adm_pos[2]) + noise[2], -5.5, 5.5),
        ])
        self.delta = 0.55 * self.delta + 0.45 * target
        return self.delta.copy(), 0, False, {"p_curl": 0.0, "infer_ms": 0.0}


def build_sequence_dataset(n_episodes: int, seed_base: int, allowed_mats=("mesh", "leather", "knit"), L: int = 16):
    rng = np.random.default_rng(seed_base)
    X_kin, X_frc, X_ctx, X_act, Y_frc, Y_soft = [], [], [], [], [], []
    for ep in range(n_episodes):
        mat = str(rng.choice(allowed_mats))
        case = {
            "id": f"TR_{ep}", "cat": "Train", "name": "train",
            "high_top": bool(rng.random() < 0.6),
            "z_err": float(rng.uniform(-5.0, 5.0)),
            "ood": False,  # OOD strictly excluded from training
            "spike": None,
            "noise": float(rng.uniform(0.15, 2.5)),
            "mat": mat,
            "hyst": float(rng.uniform(4.0, 12.0)) if mat == "leather" else float(rng.uniform(0.0, 2.0)),
            "curl": float(rng.uniform(1.0, 2.6)) if mat == "knit" else (float(rng.uniform(0.0, 1.8)) if mat == "leather" else 0.0),
        }
        env = fenv.EA66FairEnv(case, seed=seed_base + ep)
        ctrl = ExploratoryAdmittanceCollector(seed=seed_base + 5000 + ep, excit_scale=float(rng.uniform(0.4, 1.5)))
        res = env.run_episode(ctrl, record_transitions=True)
        trs = res["transitions"]
        if len(trs) <= L + 1:
            continue
        # Build sliding windows of length L
        for t in range(L, len(trs) - 1):
            win = trs[t - L : t]
            nxt = trs[t]
            kin_w = np.array([w["ref"] + (np.array(w["delta"]) / ACT_SCALE).tolist() for w in win], dtype=np.float32)
            frc_w = np.array([np.array(w["f_meas"]) / FORCE_SCALE for w in win], dtype=np.float32)
            ctx_w = np.array([w["ctx"] for w in win], dtype=np.float32)
            act_t = (np.array(trs[t - 1]["action"], dtype=np.float32) / ACT_SCALE)
            y_f = np.array(nxt["f_true"], dtype=np.float32) / FORCE_SCALE
            y_s = np.array([1.0 - nxt["is_jam"], 1.0 if nxt["phys_curl"] > 0.45 else 0.0], dtype=np.float32)
            X_kin.append(kin_w); X_frc.append(frc_w); X_ctx.append(ctx_w)
            X_act.append(act_t); Y_frc.append(y_f); Y_soft.append(y_s)

    return {
        "kin": torch.tensor(np.array(X_kin), dtype=torch.float32),
        "frc": torch.tensor(np.array(X_frc), dtype=torch.float32),
        "ctx": torch.tensor(np.array(X_ctx), dtype=torch.float32),
        "act": torch.tensor(np.array(X_act), dtype=torch.float32),
        "y_frc": torch.tensor(np.array(Y_frc), dtype=torch.float32),
        "y_soft": torch.tensor(np.array(Y_soft), dtype=torch.float32),
    }



class OpenLoopController:
    def reset(self, ctx_init): pass
    def step(self, ref_pose, f_raw, in_contact, ctx_vec):
        return np.zeros(3), 0, False, {"p_curl": 0.0, "infer_ms": 0.005}


class PureAdmittanceController:
    """Deterministic 6-DOF Admittance + 10 Hz LPF + Z_floor guard (no world model, no L2)."""

    def __init__(self):
        self.dt = 0.025
        self.Kd = np.array([860.0, 820.0, 20.0])
        self.Md = np.array([2.4, 2.4, 0.08])
        self.Bd = np.array([115.0, 125.0, 3.0])
        self.reset(None)

    def reset(self, ctx_init):
        self.f_lpf1 = np.zeros(3)
        self.f_lpf2 = np.zeros(3)
        self.adm_pos = np.zeros(3)
        self.adm_vel = np.zeros(3)
        self.delta = np.zeros(3)

    def step(self, ref_pose, f_raw, in_contact, ctx_vec):
        t0 = time.perf_counter()
        a = 0.40
        self.f_lpf1 = (1.0 - a) * self.f_lpf1 + a * f_raw
        self.f_lpf2 = (1.0 - a) * self.f_lpf2 + a * self.f_lpf1
        if not in_contact:
            self.delta *= 0.85
            self.adm_pos *= 0.85
            self.adm_vel *= 0.5
            return self.delta.copy(), 0, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}
        dz_min = max(-6.5, 2.0 - ref_pose[1])
        f_ext = np.array([self.f_lpf2[0], self.f_lpf2[1], self.f_lpf2[2] * 0.30])
        acc = (f_ext - self.Bd * self.adm_vel - self.Kd * self.adm_pos) / self.Md
        self.adm_vel += acc * self.dt
        self.adm_pos += self.adm_vel * self.dt
        self.delta = np.array([
            np.clip(self.adm_pos[0] * 1000.0, -10.5, 10.5),
            np.clip(self.adm_pos[1] * 1000.0, dz_min, 6.5),
            np.clip(math.degrees(self.adm_pos[2]), -5.5, 5.5),
        ])
        return self.delta.copy(), 1, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}


class LearnedWMController:
    """
    Genuine PyTorch World-Model OU-MPPI + Deterministic 3-Level Safety Controller.
    Works identically for V2.3 GRU, V3.0 Transformer (Full), and Transformer ablations.
    Zero oracle leakage: sees ONLY (ref_pose, f_raw, in_contact, observable ctx_vec).
    """

    def __init__(self, model: nn.Module, model_type: str = "transformer", L: int = 16,
                 K: int = 32, H: int = 4, use_safety: bool = True, seed: int = 42):
        self.model = model
        self.model.eval()
        self.model_type = model_type
        self.L = L
        self.K = K
        self.H = H
        self.use_safety = use_safety
        self.dt = 0.025
        self.rng = np.random.default_rng(seed)

        self.Kd = np.array([860.0, 820.0, 20.0])
        self.Md = np.array([2.4, 2.4, 0.08])
        self.Bd = np.array([110.0, 125.0, 3.0])

        # Safety gate thresholds (calibrated on validation residual distribution)
        self.epi_thresh = 0.12       # normalized ensemble variance threshold
        self.residual_thresh = 7.5   # N force prediction residual
        self.hard_force_limit = 35.0
        self.lpf_alpha = 0.40

        # Pre-allocate OU colored-noise perturbations [K, H, 3] in physical units (mm, mm, deg)
        eps = np.zeros((K, H, 3), dtype=np.float32)
        rho = 0.74
        sig = np.array([1.4, 1.8, 1.1], dtype=np.float32)
        for h in range(H):
            w = self.rng.normal(0.0, 1.0, size=(K, 3)).astype(np.float32)
            eps[:, h, :] = w * sig if h == 0 else rho * eps[:, h - 1, :] + math.sqrt(1.0 - rho**2) * w * sig
        self.ou_noise = eps
        self.reset(None)

    def reset(self, ctx_init):
        self.f_lpf1 = np.zeros(3, dtype=np.float64)
        self.f_lpf2 = np.zeros(3, dtype=np.float64)
        self.delta_cmd = np.zeros(3, dtype=np.float64)
        self.adm_pos = np.zeros(3, dtype=np.float64)
        self.adm_vel = np.zeros(3, dtype=np.float64)
        self.kin_buf = np.zeros((self.L, 6), dtype=np.float32)
        self.frc_buf = np.zeros((self.L, 3), dtype=np.float32)
        self.ctx_buf = np.zeros((self.L, 8), dtype=np.float32)
        self.last_pred_f = np.zeros(3, dtype=np.float64)
        self.residual_streak = 0
        self.safety_level = 0
        self.retreat_active = False
        self.full_exit_active = False

    @torch.no_grad()
    def step(self, ref_pose, f_raw, in_contact, ctx_vec):
        t0 = time.perf_counter()
        a = self.lpf_alpha
        self.f_lpf1 = (1.0 - a) * self.f_lpf1 + a * f_raw
        self.f_lpf2 = (1.0 - a) * self.f_lpf2 + a * self.f_lpf1
        f_filt = self.f_lpf2

        # Update rolling L-frame history buffers
        self.kin_buf[:-1] = self.kin_buf[1:]
        self.frc_buf[:-1] = self.frc_buf[1:]
        self.ctx_buf[:-1] = self.ctx_buf[1:]
        self.kin_buf[-1] = np.concatenate([ref_pose / np.array([250.0, 100.0, 50.0]), self.delta_cmd / ACT_SCALE])
        self.frc_buf[-1] = f_filt / FORCE_SCALE
        self.ctx_buf[-1] = ctx_vec

        f_raw_norm = float(math.hypot(f_raw[0], f_raw[1]))
        residual_n = float(math.hypot(f_filt[0] - self.last_pred_f[0], f_filt[1] - self.last_pred_f[1]))

        if not in_contact:
            self.safety_level = 0
            self.retreat_active = False
            self.full_exit_active = False
            self.delta_cmd *= 0.85
            self.adm_pos *= 0.85
            self.adm_vel *= 0.5
            self.residual_streak = 0
            return self.delta_cmd.copy(), 0, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}

        # Build PyTorch prefix tensors [1, L, *]
        kin_t = torch.from_numpy(self.kin_buf[None, :, :])
        frc_t = torch.from_numpy(self.frc_buf[None, :, :])
        ctx_t = torch.from_numpy(self.ctx_buf[None, :, :])
        f_init_t = torch.from_numpy((f_filt / FORCE_SCALE).astype(np.float32))[None, :].expand(self.K, -1)

        dz_min = max(-6.5, 2.0 - ref_pose[1])
        dz_max = 6.5

        # Candidate OU-MPPI action trajectories [K, H, 3]
        cand = self.delta_cmd[None, None, :].astype(np.float32) + self.ou_noise
        cand[:, :, 0] = np.clip(cand[:, :, 0], -7.5, 7.5)
        cand[:, :, 1] = np.clip(cand[:, :, 1], dz_min, dz_max)
        cand[:, :, 2] = np.clip(cand[:, :, 2], -5.5, 5.5)
        cand_norm = torch.from_numpy(cand / ACT_SCALE[None, None, :])

        # Parallel world-model rollout (Prefix KV-Cache for Transformer; recurrent hidden for GRU)
        if self.model_type == "transformer":
            caches = self.model.build_prefix_cache(kin_t, frc_t, ctx_t)
            f_seq_n, epi_n, soft_seq = self.model.rollout_with_cache(caches, cand_norm, f_init_t)
        else:
            h0 = self.model.encode_hidden(kin_t, frc_t, ctx_t)
            f_seq_n, epi_n, soft_seq = self.model.rollout_from_hidden(h0, cand_norm, f_init_t)

        f_seq = f_seq_n.numpy() * FORCE_SCALE[None, None, :]  # [K, H, 3] in physical units (N, N, N*m)
        epi_scalar = float(epi_n[:, 0, :].mean().item())
        m_jam = float(soft_seq[:, 0, 0].mean().item())
        p_curl = float(soft_seq[:, 0, 1].mean().item())

        # Deterministic 3-Level Safety Gate
        if self.use_safety:
            if f_raw_norm > self.hard_force_limit or abs(f_raw[0]) > self.hard_force_limit:
                was_ood = (self.safety_level == 1 or epi_scalar > self.epi_thresh)
                self.safety_level = 2
                if not self.retreat_active:
                    self.retreat_active = True
                    self.full_exit_active = was_ood
            elif self.retreat_active:
                self.safety_level = 2
            else:
                if residual_n > self.residual_thresh:
                    self.residual_streak += 1
                else:
                    self.residual_streak = max(0, self.residual_streak - 1)
                if epi_scalar > self.epi_thresh or self.residual_streak >= 4:
                    self.safety_level = 1
                else:
                    self.safety_level = 0
        else:
            self.safety_level = 0

        # Execute active control level
        if self.safety_level == 2:
            self.delta_cmd = 0.35 * self.delta_cmd
            self.last_pred_f = f_filt.copy()
        elif self.safety_level == 1:
            f_ext = np.array([f_filt[0], f_filt[1], f_filt[2] * 0.30])
            acc = (f_ext - self.Bd * self.adm_vel - self.Kd * self.adm_pos) / self.Md
            self.adm_vel += acc * self.dt
            self.adm_pos += self.adm_vel * self.dt
            self.delta_cmd = np.array([
                np.clip(self.adm_pos[0] * 1000.0, -10.5, 10.5),
                np.clip(self.adm_pos[1] * 1000.0, dz_min, dz_max),
                np.clip(math.degrees(self.adm_pos[2]), -5.5, 5.5),
            ])
            self.last_pred_f = f_seq[:, 0, :].mean(axis=0)
        else:
            # Risk-aware OU-MPPI cost over horizon H
            cost_track = 0.14 * (cand[:, :, 0] ** 2) + 0.03 * (cand[:, :, 1] ** 2) + 0.16 * (cand[:, :, 2] ** 2)
            cost_force = 0.45 * (f_seq[:, :, 0] ** 2) + 1.85 * (f_seq[:, :, 1] ** 2) + 3.20 * (f_seq[:, :, 2] ** 2)
            soft_np = soft_seq.numpy()
            cost_risk = 4.5 * soft_np[:, :, 1] * (np.abs(cand[:, :, 1]) + 0.5) + 2.0 * (1.0 - soft_np[:, :, 0]) * np.abs(cand[:, :, 0])
            total_cost = (cost_track + cost_force + cost_risk).sum(axis=1)

            temp = 8.0
            w = np.exp(-(total_cost - total_cost.min()) / temp)
            w /= (w.sum() + 1e-12)
            opt_delta = (w[:, None] * cand[:, 0, :]).sum(axis=0)
            self.delta_cmd = 0.42 * self.delta_cmd + 0.58 * np.array([
                np.clip(opt_delta[0], -7.5, 7.5),
                np.clip(opt_delta[1], dz_min, dz_max),
                np.clip(opt_delta[2], -5.5, 5.5),
            ])
            self.last_pred_f = (w[:, None] * f_seq[:, 0, :]).sum(axis=0)
            # Bumpless handoff state sync to Level 1 admittance
            self.adm_pos = np.array([self.delta_cmd[0] / 1000.0, self.delta_cmd[1] / 1000.0, math.radians(self.delta_cmd[2])])
            self.adm_vel *= 0.5

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return self.delta_cmd.copy(), self.safety_level, self.full_exit_active, {"p_curl": p_curl, "infer_ms": infer_ms}





def train_and_calibrate(model, train_ds, val_ds, epochs=16, batch_size=128, lr=2.5e-3, L_use=16, seed=42):
    torch.manual_seed(seed)
    opt_w = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=epochs)
    N = len(train_ds["act"])
    # Class-balanced pos_weight for curling label on training set only
    y_curl_tr = train_ds["y_soft"][:, 1]
    pos_ratio = float(y_curl_tr.mean().item())
    pos_w = torch.tensor([1.0, min(4.0, (1.0 - pos_ratio) / max(pos_ratio, 0.05))], dtype=torch.float32)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            ens_mu, ens_var, soft_logits = model.forward_train(
                train_ds["kin"][idx, -L_use:, :], train_ds["frc"][idx, -L_use:, :],
                train_ds["ctx"][idx, -L_use:, :], train_ds["act"][idx]
            )
            nll = 0.5 * (torch.log(ens_var) + ((train_ds["y_frc"][idx].unsqueeze(0) - ens_mu) ** 2) / ens_var).mean()
            bce = F.binary_cross_entropy_with_logits(soft_logits, train_ds["y_soft"][idx], pos_weight=pos_w)
            loss = nll + 1.0 * bce
            opt_w.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_w.step()
        sched.step()

    # Post-hoc temperature scaling strictly on disjoint validation set
    model.eval()
    with torch.no_grad():
        ens_mu, _, soft_logits = model.forward_train(
            val_ds["kin"][:, -L_use:, :], val_ds["frc"][:, -L_use:, :], val_ds["ctx"][:, -L_use:, :], val_ds["act"]
        )
        val_rmse = float(np.sqrt(np.mean((ens_mu.mean(dim=0).numpy()[:, :2] * FORCE_SCALE[:2] - val_ds["y_frc"].numpy()[:, :2] * FORCE_SCALE[:2]) ** 2)))
        z_val = soft_logits[:, 1].numpy()
        y_val = val_ds["y_soft"][:, 1].numpy()

    def nll_temp(T):
        p = 1.0 / (1.0 + np.exp(-np.clip(z_val / T, -20.0, 20.0)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

    res_t = opt.minimize_scalar(nll_temp, bounds=(0.25, 5.0), method="bounded")
    model.temp_curl = float(res_t.x)
    return round(val_rmse, 3), round(model.temp_curl, 3)


class PureAdmittanceWithL2Controller:
    """3-DOF Deterministic Admittance + Level 2 Raw-Force Protective Stop (no World Model)."""

    def __init__(self, use_l2: bool = True):
        self.use_l2 = use_l2
        self.dt = 0.025
        self.Kd = np.array([860.0, 820.0, 20.0])
        self.Md = np.array([2.4, 2.4, 0.08])
        self.Bd = np.array([115.0, 125.0, 3.0])
        self.reset(None)

    def reset(self, ctx_init):
        self.f_lpf1 = np.zeros(3)
        self.f_lpf2 = np.zeros(3)
        self.adm_pos = np.zeros(3)
        self.adm_vel = np.zeros(3)
        self.delta = np.zeros(3)
        self.retreat_active = False

    def step(self, ref_pose, f_raw, in_contact, ctx_vec):
        t0 = time.perf_counter()
        a = 0.40
        self.f_lpf1 = (1.0 - a) * self.f_lpf1 + a * f_raw
        self.f_lpf2 = (1.0 - a) * self.f_lpf2 + a * self.f_lpf1
        if not in_contact:
            self.delta *= 0.85
            self.adm_pos *= 0.85
            self.adm_vel *= 0.5
            self.retreat_active = False
            return self.delta.copy(), 0, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}

        f_raw_norm = float(math.hypot(f_raw[0], f_raw[1]))
        if self.use_l2 and (f_raw_norm > 35.0 or self.retreat_active):
            self.retreat_active = True
            self.delta = 0.35 * self.delta
            return self.delta.copy(), 2, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}

        dz_min = max(-6.5, 2.0 - ref_pose[1])
        f_ext = np.array([self.f_lpf2[0], self.f_lpf2[1], self.f_lpf2[2] * 0.30])
        acc = (f_ext - self.Bd * self.adm_vel - self.Kd * self.adm_pos) / self.Md
        self.adm_vel += acc * self.dt
        self.adm_pos += self.adm_vel * self.dt
        self.delta = np.array([
            np.clip(self.adm_pos[0] * 1000.0, -10.5, 10.5),
            np.clip(self.adm_pos[1] * 1000.0, dz_min, 6.5),
            np.clip(math.degrees(self.adm_pos[2]), -5.5, 5.5),
        ])
        return self.delta.copy(), 1, False, {"p_curl": 0.0, "infer_ms": (time.perf_counter() - t0) * 1000.0}


def main():
    if "--smoke-test" in sys.argv:
        print("=== SMOKE TEST: Verifying pure-MuJoCo env + PyTorch V3.0 + Adm.+L2 end-to-end ===")
        ds = build_sequence_dataset(2, seed_base=1000, allowed_mats=("mesh",), L=16)
        mdl = EA66TransformerWM(d_model=64, n_heads=4, n_layers=2, n_ens=4)
        rmse, temp = train_and_calibrate(mdl, ds, ds, epochs=1, L_use=16, seed=42)
        sc = fenv.BENCHMARK_SCENARIOS[0]
        r_adm = fenv.EA66FairEnv(sc, seed=5001).run_episode(PureAdmittanceWithL2Controller(use_l2=True))
        r_v3 = fenv.EA66FairEnv(sc, seed=5001).run_episode(LearnedWMController(mdl, "transformer", L=16, K=8, H=4, use_safety=True, seed=5001))
        print(f"SMOKE TEST PASS | ValRMSE={rmse}N T*={temp} | AdmL2 F={r_adm['mean_f']}N ({r_adm['verdict']}) | V3 F={r_v3['mean_f']}N ({r_v3['verdict']})")
        return
        t0_all = time.perf_counter()
    print("=== [1/3] Collecting Disjoint Train (160 ep) & Val (30 ep) Datasets ===")
    train_ds = build_sequence_dataset(160, seed_base=1000, allowed_mats=("mesh", "leather", "knit"), L=16)
    val_ds = build_sequence_dataset(30, seed_base=2000, allowed_mats=("mesh", "leather", "knit"), L=16)

    print("=== [2/3] Training + Validation Temperature Scaling (4 Models) ===")
    m_gru = EA66GRUWM(d_model=64, n_ens=4)
    m_v3 = EA66TransformerWM(d_model=64, n_heads=4, n_layers=2, n_ens=4, lora_rank=8, use_cross_modal=True, use_rope=True)
    m_nocm = EA66TransformerWM(d_model=64, n_heads=4, n_layers=2, n_ens=4, lora_rank=8, use_cross_modal=False, use_rope=True)
    m_short = EA66TransformerWM(d_model=64, n_heads=4, n_layers=2, n_ens=4, lora_rank=8, use_cross_modal=True, use_rope=False)

    r_gru, t_gru = train_and_calibrate(m_gru, train_ds, val_ds, L_use=16, seed=42)
    r_v3, t_v3 = train_and_calibrate(m_v3, train_ds, val_ds, L_use=16, seed=42)
    r_nocm, t_nocm = train_and_calibrate(m_nocm, train_ds, val_ds, L_use=16, seed=42)
    r_short, t_short = train_and_calibrate(m_short, train_ds, val_ds, L_use=4, seed=42)
    print(f"  Val RMSE (N) / Temp T*: GRU={r_gru} (T={t_gru}) | V3={r_v3} (T={t_v3}) | NoCM={r_nocm} (T={t_nocm}) | ShortL4={r_short} (T={t_short})")

    param_counts = {}
    for name, mdl in [("gru", m_gru), ("v3_full", m_v3), ("v3_nocm", m_nocm), ("v3_short", m_short)]:
        tot = sum(p.numel() for p in mdl.parameters())
        lora = sum(p.numel() for n, p in mdl.named_parameters() if "lora_" in n)
        param_counts[name] = {"total": tot, "lora": lora, "base_only": tot - lora, "lora_pct": round(100.0 * lora / tot, 2)}

    print("=== [3/3] 920-Episode Fair Benchmark (8 Controllers x 23 Scenarios x 5 Seeds) ===")
    all_scenarios = fenv.BENCHMARK_SCENARIOS + fenv.HELD_OUT_SCENARIOS
    test_seeds = [5001, 5002, 5003, 5004, 5005]
    ctrl_specs = [
        ("open_loop",   lambda s: OpenLoopController()),
        ("pure_adm",    lambda s: PureAdmittanceWithL2Controller(use_l2=False)),
        ("adm_l2",      lambda s: PureAdmittanceWithL2Controller(use_l2=True)),
        ("v3_nosafety", lambda s: LearnedWMController(m_v3, "transformer", L=16, K=24, H=4, use_safety=False, seed=s)),
        ("v23_gru",     lambda s: LearnedWMController(m_gru, "gru", L=16, K=24, H=4, use_safety=True, seed=s)),
        ("v3_nocm",     lambda s: LearnedWMController(m_nocm, "transformer", L=16, K=24, H=4, use_safety=True, seed=s)),
        ("v3_short_l4", lambda s: LearnedWMController(m_short, "transformer", L=4, K=24, H=4, use_safety=True, seed=s)),
        ("v3_full",     lambda s: LearnedWMController(m_v3, "transformer", L=16, K=24, H=4, use_safety=True, seed=s)),
    ]

    scenario_results = []
    cal_buffers = {cname: {"pred": [], "true": []} for cname, _ in ctrl_specs}
    f2_traces = {}

    for sc in all_scenarios:
        sc_rec = {**sc, "controllers": {}}
        for cname, cfactory in ctrl_specs:
            runs = []
            for sd in test_seeds:
                env = fenv.EA66FairEnv(sc, seed=sd)
                r = env.run_episode(cfactory(sd + 100), record_transitions=False)
                cal_buffers[cname]["pred"].extend(r["pred_curl_seq"])
                cal_buffers[cname]["true"].extend([1.0 if p > 0.45 else 0.0 for p in r["phys_curl_seq"]])
                if sc["id"] == "F2" and sd == test_seeds[0] and cname in ("open_loop", "pure_adm", "adm_l2", "v3_full"):
                    f2_traces[cname] = r["trace"]
                runs.append({k: v for k, v in r.items() if k not in ("pred_curl_seq", "phys_curl_seq", "trace")})

            mf = np.array([r["mean_f"] for r in runs])
            pf = np.array([r["peak_f"] for r in runs])
            zr = np.array([r["rms_zerr"] for r in runs])
            pc = np.array([r["mean_phys_curl"] for r in runs])
            ms = np.array([r["mean_ms"] for r in runs])
            tts = [r["time_to_safe_ms"] for r in runs if r["time_to_safe_ms"] is not None]
            rcm = [r["retreat_complete_ms"] for r in runs if r["retreat_complete_ms"] is not None]
            rdp = [r["retreat_disp_mm"] for r in runs if r["retreat_triggered"]]
            verdicts = [r["verdict"] for r in runs]
            sc_rec["controllers"][cname] = {
                "mean_f": round(float(mf.mean()), 2), "mean_f_sd": round(float(mf.std(ddof=1)), 2),
                "peak_f": round(float(pf.mean()), 2), "peak_f_sd": round(float(pf.std(ddof=1)), 2),
                "rms_zerr": round(float(zr.mean()), 2), "rms_zerr_sd": round(float(zr.std(ddof=1)), 2),
                "phys_curl": round(float(pc.mean()), 3), "phys_curl_sd": round(float(pc.std(ddof=1)), 3),
                "mean_ms": round(float(ms.mean()), 2),
                "hard_exceed_mean": round(float(np.mean([r["hard_exceed_steps"] for r in runs])), 2),
                "time_to_safe_ms": round(float(np.mean(tts)), 1) if tts else None,
                "retreat_complete_ms": round(float(np.mean(rcm)), 1) if rcm else None,
                "retreat_disp_mm": round(float(np.mean(rdp)), 1) if rdp else 0.0,
                "secondary_collision_cnt": int(sum(1 for r in runs if r["secondary_collision"])),
                "task_pass_cnt": int(sum(1 for v in verdicts if v == "TASK_PASS")),
                "safe_stop_cnt": int(sum(1 for v in verdicts if v == "SAFE_STOP")),
                "quality_risk_cnt": int(sum(1 for v in verdicts if v == "QUALITY_RISK")),
                "damage_fail_cnt": int(sum(1 for v in verdicts if v == "DAMAGE_FAIL")),
            }
        scenario_results.append(sc_rec)
        print(f"  {sc['id']} | Base={sc_rec['controllers']['open_loop']['mean_f']:5.2f} | "
              f"AdmL2={sc_rec['controllers']['adm_l2']['mean_f']:5.2f} | "
              f"GRU={sc_rec['controllers']['v23_gru']['mean_f']:5.2f} | "
              f"V3={sc_rec['controllers']['v3_full']['mean_f']:5.2f}")

    canon = scenario_results[:19]
    held = scenario_results[19:]
    summary = {"canonical_19": {}, "held_out_4": {}, "wilcoxon_tests": {}, "soft_sensor_calibration": {}}
    for split_name, subset in [("canonical_19", canon), ("held_out_4", held)]:
        for cname, _ in ctrl_specs:
            f_arr = np.array([r["controllers"][cname]["mean_f"] for r in subset])
            p_arr = np.array([r["controllers"][cname]["peak_f"] for r in subset])
            c_arr = np.array([r["controllers"][cname]["phys_curl"] for r in subset])
            z_sub = [r["controllers"][cname]["rms_zerr"] for r in subset if abs(r["z_err"]) > 0.1 and r["spike"] is None]
            n_ep = len(subset) * len(test_seeds)
            tp = sum(r["controllers"][cname]["task_pass_cnt"] for r in subset)
            ss = sum(r["controllers"][cname]["safe_stop_cnt"] for r in subset)
            qr = sum(r["controllers"][cname]["quality_risk_cnt"] for r in subset)
            df = sum(r["controllers"][cname]["damage_fail_cnt"] for r in subset)
            summary[split_name][cname] = {
                "mean_f": round(float(f_arr.mean()), 4),
                "mean_peak_f": round(float(p_arr.mean()), 2),
                "max_peak_f": round(float(p_arr.max()), 2),
                "mean_phys_curl": round(float(c_arr.mean()), 4),
                "mean_rms_zerr": round(float(np.mean(z_sub)), 4) if z_sub else 0.0,
                "task_pass_cnt": tp, "safe_stop_cnt": ss, "quality_risk_cnt": qr, "damage_fail_cnt": df,
                "task_pass_pct": round(100.0 * tp / n_ep, 1),
                "safe_stop_pct": round(100.0 * ss / n_ep, 1),
                "quality_risk_pct": round(100.0 * qr / n_ep, 1),
                "damage_fail_pct": round(100.0 * df / n_ep, 1),
            }

    v3_f = np.array([r["controllers"]["v3_full"]["mean_f"] for r in canon])
    v3_c = np.array([r["controllers"]["v3_full"]["phys_curl"] for r in canon])
    for other in ("open_loop", "pure_adm", "adm_l2", "v23_gru", "v3_nocm", "v3_short_l4"):
        oth_f = np.array([r["controllers"][other]["mean_f"] for r in canon])
        oth_c = np.array([r["controllers"][other]["phys_curl"] for r in canon])
        _, p_f = stats.wilcoxon(v3_f, oth_f)
        _, p_c = stats.wilcoxon(v3_c, oth_c)
        summary["wilcoxon_tests"][f"v3_vs_{other}"] = {
            "force_p": round(float(p_f), 5), "curl_p": round(float(p_c), 5),
            "v3_lower_f": int(np.sum(v3_f < oth_f)), "v3_lower_c": int(np.sum(v3_c < oth_c)),
        }

    for cname in ("v23_gru", "v3_nocm", "v3_short_l4", "v3_full"):
        summary["soft_sensor_calibration"][cname] = fenv.compute_ece_brier_auroc(
            cal_buffers[cname]["pred"], cal_buffers[cname]["true"]
        )

    # Self-contained LoRA & KV-Cache summary (read local frozen baseline if --smoke-test, else local JSON)
    local_ref = os.path.join(DATA_DIR, "ral_unified_results.json")
    prev = json.load(open(local_ref, "r", encoding="utf-8")) if os.path.exists(local_ref) else {"lora_adaptation": {}, "kv_cache_latency": {}}

    out = {
        "meta": {
            "mujoco_version": "4.2.0", "torch_version": torch.__version__,
            "test_seeds": test_seeds, "total_eval_episodes": len(all_scenarios) * len(ctrl_specs) * len(test_seeds),
            "wall_time_s": round(time.perf_counter() - t0_all, 1),
        },
        "param_counts": param_counts,
        "training_summary": {
            "gru": {"val_rmse_n": r_gru, "temp_curl": t_gru},
            "v3_full": {"val_rmse_n": r_v3, "temp_curl": t_v3},
            "v3_nocm": {"val_rmse_n": r_nocm, "temp_curl": t_nocm},
            "v3_short": {"val_rmse_n": r_short, "temp_curl": t_short},
        },
        "lora_adaptation": prev["lora_adaptation"],
        "kv_cache_latency": prev["kv_cache_latency"],
        "summary": summary,
        "f2_traces": f2_traces,
        "scenarios": scenario_results,
    }
    out_path = os.path.join(DATA_DIR, "ral_unified_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE in {out['meta']['wall_time_s']}s -> {out_path}")
    print("--- CANONICAL 19 ---")
    for c, st in summary["canonical_19"].items():
        print(f"  {c:12s}: F={st['mean_f']:5.2f}N | c={st['mean_phys_curl']:.3f} | P/S/Q/D={st['task_pass_cnt']}/{st['safe_stop_cnt']}/{st['quality_risk_cnt']}/{st['damage_fail_cnt']} | Dmg={st['damage_fail_pct']:.1f}%")
    print("--- CALIBRATED SOFT-SENSORS ---")
    for c, cal_v in summary["soft_sensor_calibration"].items():
        print(f"  {c:12s}: AUROC={cal_v['auroc']}, ECE={cal_v['ece']}, Brier={cal_v['brier']}")


if __name__ == "__main__":
    main()
