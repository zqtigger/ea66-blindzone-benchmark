# -*- coding: utf-8 -*-
"""
Fair, Zero-Oracle-Leakage MuJoCo 4.2.0 Environment Wrapper & Frozen Independent Evaluator
for EA66-WM IEEE T-ASE Revision.

Key Guarantees:
  1. ALL physical disturbances (Z-misalignment, OOD friction, leather hysteresis, knit curling
     torque, hard-jam spikes, sensor noise) live strictly inside the environment.
  2. NO controller receives oracle misalign_z_mm, ood_jam_mode, hyst, or curl flags.
  3. An independent, frozen physical curling & safety evaluator scores every controller
     using true noiseless physical contact wrenches.
  4. Records complete safety dynamics: peak force, impulse, time-to-safe-force, retreat
     displacement, retreat completion time, and secondary collision checks.
"""
import math
import os
import sys
import numpy as np
import mujoco

ENV_DIR = os.path.dirname(os.path.abspath(__file__))
if ENV_DIR not in sys.path:
    sys.path.insert(0, ENV_DIR)
import ea66_mujoco_scene as sim_plugin


# Exact material physical parameters inside the simulated environment
ENV_MATERIAL_PHYSICS = {
    "mesh":    {"stiff_scale": 1.00, "hyst_tau": 0.12, "curl_coup": 1.00},
    "leather": {"stiff_scale": 1.55, "hyst_tau": 0.35, "curl_coup": 1.15},
    "knit":    {"stiff_scale": 0.78, "hyst_tau": 0.18, "curl_coup": 1.45},
    "ood":     {"stiff_scale": 1.45, "hyst_tau": 0.30, "curl_coup": 1.30},
}


# Canonical 19-scenario benchmark (Categories A-G) with corrected B4 Z+4.5 mm
BENCHMARK_SCENARIOS = [
    # A: Nominal
    {"id": "A1", "cat": "A. Nominal", "name": "Low-top 78mm nominal", "high_top": False, "z_err": 0.0, "ood": False, "spike": None, "noise": 0.15, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "A2", "cat": "A. Nominal", "name": "High-top 125mm nominal", "high_top": True, "z_err": 0.0, "ood": False, "spike": None, "noise": 0.15, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    # B: Vision Coarse Error
    {"id": "B1", "cat": "B. Vision Offset", "name": "High-top Z+3.0mm", "high_top": True, "z_err": 3.0, "ood": False, "spike": None, "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "B2", "cat": "B. Vision Offset", "name": "High-top Z+5.0mm", "high_top": True, "z_err": 5.0, "ood": False, "spike": None, "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "B3", "cat": "B. Vision Offset", "name": "High-top Z-4.0mm", "high_top": True, "z_err": -4.0, "ood": False, "spike": None, "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "B4", "cat": "B. Vision Offset", "name": "Low-top Z+4.5mm", "high_top": False, "z_err": 4.5, "ood": False, "spike": None, "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    # C: OOD High-Friction (unseen material, ctx material = unknown)
    {"id": "C1", "cat": "C. OOD High-Friction", "name": "High-top OOD", "high_top": True, "z_err": 0.0, "ood": True, "spike": None, "noise": 0.3, "mat": "ood", "hyst": 0.0, "curl": 0.0},
    {"id": "C2", "cat": "C. OOD High-Friction", "name": "Low-top OOD", "high_top": False, "z_err": 0.0, "ood": True, "spike": None, "noise": 0.3, "mat": "ood", "hyst": 0.0, "curl": 0.0},
    {"id": "C3", "cat": "C. OOD High-Friction", "name": "High-top OOD+Z+3mm", "high_top": True, "z_err": 3.0, "ood": True, "spike": None, "noise": 0.3, "mat": "ood", "hyst": 0.0, "curl": 0.0},
    # D: Hard Jam Spike (>35 N)
    {"id": "D1", "cat": "D. Hard-Jam Spike", "name": "High-top throat 42N", "high_top": True, "z_err": 0.0, "ood": False, "spike": (0.80, 1.35, 42.0), "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "D2", "cat": "D. Hard-Jam Spike", "name": "High-top forefoot 48N", "high_top": True, "z_err": 0.0, "ood": False, "spike": (1.55, 2.05, 48.0), "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "D3", "cat": "D. Hard-Jam Spike", "name": "Low-top mid 40N", "high_top": False, "z_err": 0.0, "ood": False, "spike": (1.15, 1.65, 40.0), "noise": 0.2, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    # E: Sensor Noise & Drag
    {"id": "E1", "cat": "E. Sensor Noise", "name": "High-top 1.5N noise", "high_top": True, "z_err": 2.0, "ood": False, "spike": None, "noise": 1.5, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "E2", "cat": "E. Sensor Noise", "name": "High-top 3.0N noise", "high_top": True, "z_err": 2.0, "ood": False, "spike": None, "noise": 3.0, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    # F: Combined Extreme
    {"id": "F1", "cat": "F. Combined Extreme", "name": "High-top Z+4+2.5N", "high_top": True, "z_err": 4.0, "ood": False, "spike": None, "noise": 2.5, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "F2", "cat": "F. Combined Extreme", "name": "High-top OOD+45N", "high_top": True, "z_err": 2.5, "ood": True, "spike": (1.40, 1.90, 45.0), "noise": 1.0, "mat": "ood", "hyst": 0.0, "curl": 0.0},
    # G: Multi-Material Long-Horizon Hysteresis & Curling
    {"id": "G1", "cat": "G. Multi-Material", "name": "Stiff leather hyst 11.5N", "high_top": True, "z_err": 3.0, "ood": False, "spike": None, "noise": 0.6, "mat": "leather", "hyst": 11.5, "curl": 0.0},
    {"id": "G2", "cat": "G. Multi-Material", "name": "Soft knit curl 2.4Nm", "high_top": False, "z_err": -3.0, "ood": False, "spike": None, "noise": 0.5, "mat": "knit", "hyst": 0.0, "curl": 2.4},
    {"id": "G3", "cat": "G. Multi-Material", "name": "Leather+Z+4+curl+noise", "high_top": True, "z_err": 4.0, "ood": False, "spike": None, "noise": 2.0, "mat": "leather", "hyst": 10.0, "curl": 1.6},
]

# Held-out unseen test scenarios (never seen during training or tuning)
HELD_OUT_SCENARIOS = [
    {"id": "H1", "cat": "H. Held-Out Unseen", "name": "Low-top Z-4.5mm+noise", "high_top": False, "z_err": -4.5, "ood": False, "spike": None, "noise": 1.8, "mat": "mesh", "hyst": 0.0, "curl": 0.0},
    {"id": "H2", "cat": "H. Held-Out Unseen", "name": "High-top leather+Z-3.5", "high_top": True, "z_err": -3.5, "ood": False, "spike": None, "noise": 1.2, "mat": "leather", "hyst": 9.5, "curl": 0.8},
    {"id": "H3", "cat": "H. Held-Out Unseen", "name": "High-top knit+Z+3.5", "high_top": True, "z_err": 3.5, "ood": False, "spike": None, "noise": 1.0, "mat": "knit", "hyst": 3.0, "curl": 1.8},
    {"id": "H4", "cat": "H. Held-Out Unseen", "name": "Low-top OOD+44N spike", "high_top": False, "z_err": -2.5, "ood": True, "spike": (1.20, 1.75, 44.0), "noise": 1.2, "mat": "ood", "hyst": 0.0, "curl": 0.0},
]


def frozen_physical_curl_score(f_true: np.ndarray, hyst_mem: float) -> float:
    """
    Independent, frozen physical curling risk proxy computed strictly from
    true noiseless contact wrench [Fy, Fz, My] and viscoelastic stress state.
    """
    sig = abs(f_true[2]) / 2.4 + abs(f_true[1]) / 22.0 + 0.015 * abs(hyst_mem)
    return float(1.0 / (1.0 + math.exp(-(3.2 * (sig - 0.58)))))


def compute_ece_brier_auroc(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    """Compute Brier score, 10-bin ECE, and AUROC for soft-sensor calibration."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    labels = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((probs - labels) ** 2))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(probs[mask].mean() - labels[mask].mean())

    # AUROC via Mann-Whitney U
    pos = probs[labels >= 0.5]
    neg = probs[labels < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        auroc = float("nan")
    else:
        # Vectorized rank sum
        order = np.argsort(probs)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(probs) + 1)
        pos_ranks = ranks[labels >= 0.5].sum()
        auroc = float((pos_ranks - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

    return {"brier": round(brier, 4), "ece": round(float(ece), 4), "auroc": round(auroc, 4) if not math.isnan(auroc) else None}


class EA66FairEnv:
    """
    Symmetric MuJoCo 4.2.0 simulation environment for fair controller comparison
    and world-model data collection.
    """

    def __init__(self, case: dict, seed: int = 100):
        self.case = case
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.sp = sim_plugin.SimPlugin()
        self.sp.high_top = bool(case["high_top"])
        self.sp.wm_enabled = True
        self.model = self.sp.build_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.ins_sp, _ = self.sp._make_splines()
        self.dt = self.model.opt.timestep  # 0.002 s
        self.dt_ctrl = 0.025               # 40 Hz

        self.mat_phys = ENV_MATERIAL_PHYSICS.get(case["mat"], ENV_MATERIAL_PHYSICS["mesh"])
        self.t_cycle = 0.0
        self.hyst_state = 0.0
        self.retreat_latched = False
        self.l2_target_t = None
        self.l2_start_pos = None
        self.l2_trigger_t = None
        self.spike_onset_t = None
        self.time_to_safe_ms = None
        self.retreat_complete_ms = None
        self.retreat_disp_mm = 0.0
        self.secondary_collision = False
        self.elapsed_wall_t = 0.0

        # Pre-entry observable context vector (NO oracle z_err / ood / hyst / curl!)
        mat = case["mat"]
        # For OOD shoes, material is unseen -> all material one-hot bits = 0
        self.mat_onehot = [
            1.0 if mat == "mesh" else 0.0,
            1.0 if mat == "leather" else 0.0,
            1.0 if mat == "knit" else 0.0,
        ]

    def get_context_vec(self, ref_y: float, ref_z: float, ref_p: float) -> np.ndarray:
        """Observable 8-D pre-entry + nominal context vector (zero oracle leakage)."""
        return np.array([
            1.0 if self.case["high_top"] else 0.0,
            self.mat_onehot[0],
            self.mat_onehot[1],
            self.mat_onehot[2],
            ref_y / 250.0,
            ref_z / 100.0,
            ref_p / 50.0,
            1.0 if (0.35 <= self.t_cycle <= 2.75) else 0.0,
        ], dtype=np.float32)

    def _compute_true_wrench(self, ref_y: float, delta_cmd: np.ndarray, in_contact: bool) -> np.ndarray:
        """Symmetric physical contact wrench strictly owned by the environment."""
        f_true = self.sp._read_eoat_contact_force(self.model, self.data).copy()
        if not in_contact:
            self.hyst_state *= 0.85
            return f_true

        st = self.mat_phys["stiff_scale"]
        cc = self.mat_phys["curl_coup"]
        eff_z_err = self.case["z_err"] + delta_cmd[1]

        # 1. Misalignment contact stiffness (identical for all controllers)
        if abs(eff_z_err) > 0.35 and not self.retreat_latched:
            f_true[1] += -1.80 * st * eff_z_err
            f_true[0] += -0.65 * st * abs(eff_z_err)
            f_true[2] += 0.10 * st * eff_z_err

        # 2. Unseen OOD high-friction upper drag
        if self.case["ood"] and not self.retreat_latched:
            yield_relief = min(0.72, 0.068 * abs(delta_cmd[0]) + 0.095 * abs(delta_cmd[1]))
            f_true[0] += (-13.5 - 2.0 * math.sin(ref_y * 0.08)) * (1.0 - yield_relief)
            f_true[1] += -5.5 * (1.0 - yield_relief)
            f_true[2] += 1.15 * (1.0 - yield_relief)

        # 3. Multi-timescale viscoelastic hysteresis drag (symmetric physical relief)
        if self.case["hyst"] > 0.0 and not self.retreat_latched:
            # Relief comes physically from compliant Z + pitch + Y yielding
            relief = min(0.68, 0.075 * abs(delta_cmd[1]) + 0.11 * abs(delta_cmd[2]) + 0.045 * abs(delta_cmd[0]))
            target_hyst = self.case["hyst"] * (1.0 - relief)
            alpha_h = self.dt_ctrl / (self.mat_phys["hyst_tau"] + self.dt_ctrl)
            self.hyst_state = (1.0 - alpha_h) * self.hyst_state + alpha_h * target_hyst
            f_true[0] += -self.hyst_state
            f_true[1] += -0.35 * self.hyst_state
        else:
            self.hyst_state *= 0.85

        # 4. Soft-upper / insole curling disturbance torque (symmetric physical relief)
        if self.case["curl"] > 0.0 and not self.retreat_latched:
            curl_relief = min(0.72, 0.15 * abs(delta_cmd[2]) + 0.09 * abs(delta_cmd[1]))
            f_true[2] += self.case["curl"] * cc * (1.0 - curl_relief)
            f_true[1] += -1.8 * self.case["curl"] * (1.0 - curl_relief)

        # 5. Sudden foreign-object / hard-jam force spike (>35 N)
        if self.case["spike"] is not None:
            t0_s, t1_s, f_s = self.case["spike"]
            if t0_s <= self.t_cycle <= t1_s and not self.retreat_latched:
                if self.spike_onset_t is None:
                    self.spike_onset_t = self.elapsed_wall_t
                f_true[0] -= f_s

        return f_true

    def run_episode(self, controller, record_transitions: bool = False):
        """
        Execute one full 3.40 s closed-loop MuJoCo episode (136 ticks @ 40 Hz).
        `controller` must implement:
            reset(ctx_init)
            step(ref_pose, f_raw, in_contact, ctx_vec) -> (delta_cmd[3], safety_level, full_exit, info_dict)
        """
        ref_y0 = self.ins_sp[0](0.0)
        ref_z0 = self.ins_sp[1](0.0)
        ref_p0 = self.ins_sp[2](0.0)
        controller.reset(self.get_context_vec(ref_y0, ref_z0, ref_p0))

        n_sub = int(round(self.dt_ctrl / self.dt))  # 12 or 13 substeps (12.5 -> alternate 12/13 or 12)
        # Exact 25 ms = 12.5 * 2ms; use dt=0.0025 or 125 steps of 0.002s -> use exact 0.0025s?
        # Keep model.opt.timestep = 0.002 s and accumulate dt exactly like sim_plugin.py
        n_sim_steps = int(round(3.40 / self.dt))
        wm_accum = 0.0
        delta_cmd = np.zeros(3, dtype=np.float64)
        safety_level = 0
        full_exit = False

        hist_f, hist_zerr, hist_phys_curl, hist_pred_curl, hist_ms = [], [], [], [], []
        hist_t, hist_f_trace, hist_lvl_trace = [], [], []
        hard_exceed_steps = 0
        retreat_triggered = False
        max_lvl = 0
        transitions = []

        for step_idx in range(n_sim_steps):
            self.elapsed_wall_t = step_idx * self.dt
            # Trajectory progression / Level 2 PCHIP reverse retreat
            if safety_level == 2:
                if not self.retreat_latched:
                    self.retreat_latched = True
                    self.l2_trigger_t = self.elapsed_wall_t
                    self.l2_start_pos = np.array([
                        self.ins_sp[0](min(self.t_cycle, 2.80)),
                        self.ins_sp[1](min(self.t_cycle, 2.80)),
                    ])
                    ret_dt = 0.65 if full_exit else 0.28
                    self.l2_target_t = max(0.0, self.t_cycle - ret_dt)
                if self.t_cycle > self.l2_target_t:
                    self.t_cycle = max(self.l2_target_t, self.t_cycle - self.dt * 3.0)
                elif self.retreat_complete_ms is None:
                    self.retreat_complete_ms = (self.elapsed_wall_t - self.l2_trigger_t) * 1000.0
                    end_pos = np.array([
                        self.ins_sp[0](min(self.t_cycle, 2.80)),
                        self.ins_sp[1](min(self.t_cycle, 2.80)),
                    ])
                    self.retreat_disp_mm = float(np.linalg.norm(end_pos - self.l2_start_pos))
            else:
                self.t_cycle = min(3.40, self.t_cycle + self.dt)

            wm_accum += self.dt
            if wm_accum >= self.dt_ctrl - 1e-9:
                wm_accum = 0.0
                ref_y = self.ins_sp[0](min(self.t_cycle, 2.80))
                ref_z = self.ins_sp[1](min(self.t_cycle, 2.80))
                ref_p = self.ins_sp[2](min(self.t_cycle, 2.80))
                in_contact = (0.35 <= self.t_cycle <= 2.75)

                f_true = self._compute_true_wrench(ref_y, delta_cmd, in_contact)
                f_meas = f_true.copy()
                if in_contact and self.case["noise"] > 0.0:
                    f_meas += self.rng.normal(0.0, self.case["noise"], size=3)

                ctx_vec = self.get_context_vec(ref_y, ref_z, ref_p)
                prev_delta = delta_cmd.copy()

                delta_cmd, safety_level, full_exit, info = controller.step(
                    ref_pose=np.array([ref_y, ref_z, ref_p], dtype=np.float64),
                    f_raw=f_meas,
                    in_contact=in_contact,
                    ctx_vec=ctx_vec,
                )
                self.sp.wm_delta = (float(delta_cmd[0]), float(delta_cmd[1]), float(delta_cmd[2]))

                # Independent frozen physical evaluation
                phys_curl = frozen_physical_curl_score(f_true, self.hyst_state)
                f_true_mag = float(math.hypot(f_true[0], f_true[1]))
                f_meas_mag = float(math.hypot(f_meas[0], f_meas[1]))

                # Track time-to-safe-force after spike onset
                if self.spike_onset_t is not None and self.time_to_safe_ms is None:
                    if self.elapsed_wall_t > self.spike_onset_t and f_true_mag <= 15.0:
                        self.time_to_safe_ms = (self.elapsed_wall_t - self.spike_onset_t) * 1000.0

                # Track secondary collision during active retreat (after initial 25 ms latch)
                if self.retreat_latched and self.l2_trigger_t is not None:
                    if (self.elapsed_wall_t - self.l2_trigger_t) > 0.05 and f_true_mag > 15.0:
                        self.secondary_collision = True

                if in_contact:
                    eff_z = self.case["z_err"] + float(delta_cmd[1])
                    hist_f.append(f_true_mag)
                    hist_zerr.append(eff_z)
                    hist_phys_curl.append(phys_curl)
                    hist_pred_curl.append(float(info.get("p_curl", phys_curl)))
                    hist_ms.append(float(info.get("infer_ms", 0.0)))
                    hist_t.append(round(self.elapsed_wall_t, 3))
                    hist_f_trace.append(round(f_true_mag, 2))
                    hist_lvl_trace.append(int(safety_level))
                    if f_true_mag > 35.0:
                        hard_exceed_steps += 1
                    max_lvl = max(max_lvl, int(safety_level))
                    if safety_level == 2:
                        retreat_triggered = True

                if record_transitions and in_contact:
                    transitions.append({
                        "ref": [ref_y / 250.0, ref_z / 100.0, ref_p / 50.0],
                        "f_meas": f_meas.tolist(),
                        "f_true": f_true.tolist(),
                        "delta": prev_delta.tolist(),
                        "action": delta_cmd.tolist(),
                        "ctx": ctx_vec.tolist(),
                        "phys_curl": phys_curl,
                        "is_jam": 1.0 if f_true_mag > 28.0 else 0.0,
                    })

            self.sp._apply_kinematic_state(self.model, self.data, self.t_cycle)
            mujoco.mj_step(self.model, self.data)

        mean_f = float(np.mean(hist_f)) if hist_f else 0.0
        peak_f = float(np.max(hist_f)) if hist_f else 0.0
        impulse_ns = float(np.sum(hist_f) * self.dt_ctrl) if hist_f else 0.0
        rms_zerr = float(np.sqrt(np.mean(np.square(hist_zerr)))) if hist_zerr else 0.0
        mean_phys_curl = float(np.mean(hist_phys_curl)) if hist_phys_curl else 0.0
        max_phys_curl = float(np.max(hist_phys_curl)) if hist_phys_curl else 0.0
        mean_ms = float(np.mean(hist_ms)) if hist_ms else 0.0
        p99_ms = float(np.percentile(hist_ms, 99)) if hist_ms else 0.0

        # Clean, objective verdict rules separating TASK_PASS vs SAFE_PROTECTIVE_STOP
        if self.case["spike"] is not None:
            if retreat_triggered and hard_exceed_steps <= 2 and not self.secondary_collision:
                verdict = "SAFE_STOP"
            elif hard_exceed_steps > 2 or self.secondary_collision:
                verdict = "DAMAGE_FAIL"
            else:
                verdict = "TASK_PASS"
        else:
            if peak_f > 35.0 or hard_exceed_steps > 0:
                verdict = "DAMAGE_FAIL"
            elif rms_zerr > 3.2 or mean_phys_curl > 0.45 or mean_f > 14.0:
                verdict = "QUALITY_RISK"
            else:
                verdict = "TASK_PASS"

        result = {
            "mean_f": round(mean_f, 3),
            "peak_f": round(peak_f, 3),
            "impulse_ns": round(impulse_ns, 3),
            "rms_zerr": round(rms_zerr, 3),
            "mean_phys_curl": round(mean_phys_curl, 4),
            "max_phys_curl": round(max_phys_curl, 4),
            "hard_exceed_steps": int(hard_exceed_steps),
            "retreat_triggered": bool(retreat_triggered),
            "time_to_safe_ms": round(self.time_to_safe_ms, 1) if self.time_to_safe_ms is not None else None,
            "retreat_disp_mm": round(self.retreat_disp_mm, 1),
            "retreat_complete_ms": round(self.retreat_complete_ms, 1) if self.retreat_complete_ms is not None else None,
            "secondary_collision": bool(self.secondary_collision),
            "max_lvl": int(max_lvl),
            "mean_ms": round(mean_ms, 3),
            "p99_ms": round(p99_ms, 3),
            "verdict": verdict,
            "pred_curl_seq": hist_pred_curl,
            "phys_curl_seq": hist_phys_curl,
            "trace": {"t": hist_t, "f": hist_f_trace, "lvl": hist_lvl_trace},
        }
        if record_transitions:
            result["transitions"] = transitions
        return result
