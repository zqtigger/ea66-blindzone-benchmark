# -*- coding: utf-8 -*-
"""
Auto-generates RA-L figures (Fig 4 & Fig 5) and verified LaTeX tables
directly from `ral_unified_results.json`.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(RAL_DIR, "data")
FIG_DIR = os.path.join(RAL_DIR, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "axes.linewidth": 0.8,
})


def psqd(c):
    return f"{c['task_pass_cnt']}/{c['safe_stop_cnt']}/{c['quality_risk_cnt']}/{c['damage_fail_cnt']}"


def compact_desc(r):
    col_str = "Hi" if r["high_top"] else "Lo"
    mat_map = {"mesh": "mesh", "leather": "leath", "knit": "knit", "ood": "OOD"}
    pert = []
    if abs(r["z_err"]) > 0.01:
        pert.append(f"$Z{r['z_err']:+.1f}$")
    if r["hyst"] > 0:
        pert.append(f"h{r['hyst']:.1f}")
    if r["curl"] > 0:
        pert.append(f"c{r['curl']:.1f}")
    if r["spike"] is not None:
        pert.append(f"{r['spike'][2]:.0f}N")
    if r["noise"] >= 1.0:
        pert.append(f"n{r['noise']:.1f}")
    return f"{col_str}/{mat_map[r['mat']]} ({','.join(pert) if pert else 'nom.'})"


def main():
    res = json.load(open(os.path.join(DATA_DIR, "ral_unified_results.json"), "r", encoding="utf-8"))
    canon = res["scenarios"][:19]
    held = res["scenarios"][19:]
    s19 = res["summary"]["canonical_19"]
    sh4 = res["summary"]["held_out_4"]
    cal = res["summary"]["soft_sensor_calibration"]

    # Print unrounded summary stats for exact text embedding
    pct_f = 100.0 * (1.0 - s19["v3_full"]["mean_f"] / s19["open_loop"]["mean_f"])
    pct_c = 100.0 * (1.0 - s19["v3_full"]["mean_phys_curl"] / s19["open_loop"]["mean_phys_curl"])
    pct_hf = 100.0 * (1.0 - sh4["v3_full"]["mean_f"] / sh4["v23_gru"]["mean_f"])
    pct_hz = 100.0 * (1.0 - sh4["v3_full"]["mean_rms_zerr"] / sh4["v23_gru"]["mean_rms_zerr"])
    print(f"RA-L UNROUNDED | Canon F: -{pct_f:.1f}% ({s19['open_loop']['mean_f']:.2f}->{s19['v3_full']['mean_f']:.2f}) | "
          f"Canon C: -{pct_c:.1f}% | Held F vs GRU: -{pct_hf:.1f}% ({sh4['v23_gru']['mean_f']:.2f}->{sh4['v3_full']['mean_f']:.2f}) | "
          f"Held Z vs GRU: -{pct_hz:.1f}% ({sh4['v23_gru']['mean_rms_zerr']:.2f}->{sh4['v3_full']['mean_rms_zerr']:.2f})")

    # 1. RA-L Fig 4: 4-Panel Benchmark & 8-Controller Ablation
    fig = plt.figure(figsize=(7.16, 4.95), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.25, left=0.075, right=0.985, top=0.94, bottom=0.14)

    ax1 = fig.add_subplot(gs[0, 0])
    ids = [r["id"] for r in canon]
    x = np.arange(len(ids))
    w = 0.21
    for off, k, lbl, col in [
        (-1.5 * w, "open_loop", "Open-Loop", "#cbd5e1"),
        (-0.5 * w, "adm_l2",    "Adm.+L2",   "#f59e0b"),
        ( 0.5 * w, "v23_gru",   "GRU+Safe",  "#3b82f6"),
        ( 1.5 * w, "v3_full",   "V3+Safe",   "#059669"),
    ]:
        vals = [r["controllers"][k]["mean_f"] for r in canon]
        sds = [r["controllers"][k]["mean_f_sd"] for r in canon]
        ax1.bar(x + off, vals, w, yerr=sds, label=lbl, color=col, edgecolor="#0f172a", lw=0.35, error_kw=dict(lw=0.45, capsize=0.8))
    ax1.set_xticks(x); ax1.set_xticklabels(ids, fontsize=6.2, rotation=45, ha="right")
    ax1.set_ylabel("Mean Contact Force (N)")
    ax1.set_title("(a) Mean Contact Force across A--G ($N=5$)", fontweight="bold")
    ax1.grid(axis="y", color="#e2e8f0", ls="--", lw=0.5)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.2, frameon=True)

    ax2 = fig.add_subplot(gs[0, 1])
    sub = [r for r in canon if r["id"] in ("B2", "C3", "F1", "G1", "G2", "G3")]
    sx = np.arange(len(sub))
    for off, k, lbl, col in [
        (-1.5 * w, "open_loop", "Open-Loop", "#cbd5e1"),
        (-0.5 * w, "adm_l2",    "Adm.+L2",   "#f59e0b"),
        ( 0.5 * w, "v23_gru",   "GRU+Safe",  "#3b82f6"),
        ( 1.5 * w, "v3_full",   "V3+Safe",   "#059669"),
    ]:
        vals = [r["controllers"][k]["phys_curl"] for r in sub]
        sds = [r["controllers"][k]["phys_curl_sd"] for r in sub]
        ax2.bar(sx + off, vals, w, yerr=sds, label=lbl, color=col, edgecolor="#0f172a", lw=0.4, error_kw=dict(lw=0.5, capsize=1.1))
    ax2.axhline(0.45, color="#dc2626", ls="--", lw=1.0, label="Threshold (0.45)")
    ax2.set_xticks(sx); ax2.set_xticklabels([r["id"] for r in sub])
    ax2.set_ylabel("Frozen Curling Proxy $c_{\\mathrm{proxy}}$")
    ax2.set_ylim(0, 1.25)
    ax2.set_title("(b) Wrench--Hysteresis Curling Proxy ($N=5$)", fontweight="bold")
    ax2.grid(axis="y", color="#e2e8f0", ls="--", lw=0.5)
    ax2.legend(loc="upper left", ncol=3, fontsize=5.8, frameon=True)

    ax3 = fig.add_subplot(gs[1, 0])
    tr = res["f2_traces"]
    for k, lbl, col, ls in [
        ("open_loop", "Open-Loop (Dmg)", "#dc2626", "--"),
        ("pure_adm",  "Pure Adm. (Dmg)", "#f59e0b", "-."),
        ("adm_l2",    "Adm.+L2 (Safe)",  "#2563eb", ":"),
        ("v3_full",   "V3+Safe (Safe)",  "#059669", "-"),
    ]:
        if k in tr:
            ax3.plot(tr[k]["t"], tr[k]["f"], color=col, ls=ls, lw=1.35, label=lbl)
    ax3.axhline(35.0, color="#991b1b", ls=":", lw=0.9, label="L2 Gate (35 N)")
    ax3.set_xlabel("Episode Time (s)"); ax3.set_ylabel("True Contact Force $|F|$ (N)")
    ax3.set_title("(c) Scenario F2 Trace (OOD + 45 N Spike)", fontweight="bold")
    ax3.grid(True, color="#e2e8f0", ls="--", lw=0.5)
    ax3.legend(loc="upper left", fontsize=6.0, frameon=True)

    ax4 = fig.add_subplot(gs[1, 1])
    c_ord = ["open_loop", "pure_adm", "adm_l2", "v3_nosafety", "v23_gru", "v3_nocm", "v3_short_l4", "v3_full"]
    c_lbl = ["Open-Loop", "Pure Adm.", "Adm.+L2", "V3 No-Safe", "GRU+Safe", "V3 No-CM", "V3 L=4", "V3 Full"]
    yp = np.arange(len(c_ord))
    tp = np.array([s19[c]["task_pass_pct"] for c in c_ord])
    ss = np.array([s19[c]["safe_stop_pct"] for c in c_ord])
    qr = np.array([s19[c]["quality_risk_pct"] for c in c_ord])
    df = np.array([s19[c]["damage_fail_pct"] for c in c_ord])
    ax4.barh(yp, tp, height=0.60, color="#10b981", edgecolor="#0f172a", lw=0.35, label="Task Pass")
    ax4.barh(yp, ss, left=tp, height=0.60, color="#3b82f6", edgecolor="#0f172a", lw=0.35, label="Safe Stop")
    ax4.barh(yp, qr, left=tp + ss, height=0.60, color="#fbbf24", edgecolor="#0f172a", lw=0.35, label="Quality Risk")
    ax4.barh(yp, df, left=tp + ss + qr, height=0.60, color="#ef4444", edgecolor="#0f172a", lw=0.35, label="Damage Fail")
    ax4.set_yticks(yp); ax4.set_yticklabels(c_lbl, fontsize=6.9); ax4.invert_yaxis()
    ax4.set_xlim(0, 100); ax4.set_xlabel("Episode Outcome Share (%)")
    ax4.set_title("(d) 8-Controller Ablation Breakdown (95 Ep./Ctrl)", fontweight="bold")
    ax4.legend(loc="lower center", bbox_to_anchor=(0.48, -0.38), ncol=4, fontsize=6.0, frameon=True)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig4_ral_benchmark.{ext}"), dpi=300)
    plt.close(fig)

    # 2. RA-L Fig 5: Calibrated Soft-Sensor AUROC/ECE + LoRA Adaptation
    fig2 = plt.figure(figsize=(7.16, 2.55), dpi=300, facecolor="white")
    gs2 = fig2.add_gridspec(1, 2, wspace=0.28, left=0.075, right=0.985, top=0.86, bottom=0.19)

    ax5 = fig2.add_subplot(gs2[0, 0])
    m_keys = ["v23_gru", "v3_nocm", "v3_short_l4", "v3_full"]
    m_lbls = ["GRU", "No-CM", "Short L=4", "V3 Full"]
    xm = np.arange(len(m_keys))
    wm = 0.34
    aurocs = [cal[k]["auroc"] for k in m_keys]
    eces = [cal[k]["ece"] for k in m_keys]
    ax5.bar(xm - wm / 2, aurocs, wm, color="#059669", edgecolor="#0f172a", lw=0.5, label="AUROC (Higher Better)")
    ax5.bar(xm + wm / 2, eces, wm, color="#f59e0b", edgecolor="#0f172a", lw=0.5, label="ECE (Lower Better)")
    for i, (a, e) in enumerate(zip(aurocs, eces)):
        ax5.text(i - wm / 2, a + 0.02, f"{a:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46")
        ax5.text(i + wm / 2, e + 0.02, f"{e:.3f}", ha="center", va="bottom", fontsize=6.5, color="#b45309")
    ax5.set_xticks(xm); ax5.set_xticklabels(m_lbls)
    ax5.set_ylim(0, 1.15); ax5.set_ylabel("Metric Value")
    ax5.set_title("(a) Calibrated Blind-Zone Curling Soft-Sensor", fontweight="bold")
    ax5.grid(axis="y", color="#e2e8f0", ls="--", lw=0.5)
    ax5.legend(loc="upper left", ncol=2, fontsize=6.2, frameon=True)

    ax6 = fig2.add_subplot(gs2[0, 1])
    lora = res["lora_adaptation"]
    ep_x = [0] + [h["epoch"] for h in lora["history"]]
    rmse_y = [lora["target_leather_rmse_before_n"]] + [h["val_force_rmse_n"] for h in lora["history"]]
    ax6.plot(ep_x, rmse_y, marker="o", ms=3.2, color="#059669", lw=1.5, label="Target Leather RMSE")
    ax6.axhline(lora["source_rmse_with_leather_adapter_n"], color="#dc2626", ls=":", lw=1.1, label=f"Source w/ Active LoRA ({lora['source_rmse_with_leather_adapter_n']:.2f} N)")
    ax6.axhline(lora["source_rmse_before_n"], color="#2563eb", ls="--", lw=1.1, label=f"Source Base/Bypassed ({lora['source_rmse_before_n']:.2f} N)")
    ax6.set_xlabel("LoRA Fine-Tuning Epoch (20 Leather Ep.)"); ax6.set_ylabel("Force RMSE (N)")
    ax6.set_title(f"(b) Rank-8 LoRA Adaptation ({lora['adapt_wall_time_s']:.1f} s CPU)", fontweight="bold")
    ax6.grid(True, color="#e2e8f0", ls="--", lw=0.5)
    ax6.legend(loc="upper right", fontsize=6.0, frameon=True)

    for ext in ("pdf", "png"):
        fig2.savefig(os.path.join(FIG_DIR, f"fig5_ral_calibration_lora.{ext}"), dpi=300)
    plt.close(fig2)

    # 3. Auto-generate RA-L Main Table (8 controllers, native 8pt, zero overfull)
    t_ab = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-Seed ($N=5$) 8-Controller Benchmark Across Canonical (A--G, 95 Ep./Ctrl) and Held-Out (H1--H4, 20 Ep./Ctrl) Splits}",
        r"\label{tab:ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabular}{@{}lcccccccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Controller}} & \multicolumn{5}{c}{\textbf{Canonical 19 Scenarios (A--G, 95 Ep.)}} & \multicolumn{3}{c}{\textbf{Held-Out (H1--H4, 20 Ep.)}} & \multicolumn{2}{c}{\textbf{Calib. Soft-Sens.}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
        r" & \textbf{\shortstack{Mean $|F|$\\(N)}} & \textbf{\shortstack{Avg./Max\\Pk (N)$^\dagger$}} & \textbf{$c_{\mathrm{proxy}}$} & \textbf{\shortstack{Task/Stop\\(\%)}} & \textbf{\shortstack{Dmg\\(\%)}} & \textbf{\shortstack{Mean $|F|$\\(N)}} & \textbf{\shortstack{RMS Z\\(mm)$^\ddagger$}} & \textbf{\shortstack{Dmg\\(\%)}} & \textbf{AUROC} & \textbf{ECE} \\",
        r"\midrule",
    ]
    for k, lbl in [
        ("open_loop",   "Open-Loop PCHIP"),
        ("pure_adm",    "Pure 3-DOF Adm. (No L2)"),
        ("adm_l2",      "3-DOF Adm. + L2 Gate"),
        ("v3_nosafety", "V3.0 WM (No Safety)"),
        ("v23_gru",     "V2.3 GRU + 3-Lvl Safe"),
        ("v3_nocm",     "V3.0 No-CrossModal"),
        ("v3_short_l4", "V3.0 Short ($L=4$)"),
        ("v3_full",     r"\textbf{V3.0 Full + 3-Lvl Safe}"),
    ]:
        au = f"{cal[k]['auroc']:.3f}" if k in cal else "---"
        ec = f"{cal[k]['ece']:.3f}" if k in cal else "---"
        if k == "v3_full":
            au = rf"\textbf{{{au}}}"
            ec = rf"\textbf{{{ec}}}"
        d19 = rf"\textbf{{{s19[k]['damage_fail_pct']:.1f}}}" if s19[k]["damage_fail_pct"] == 0.0 else f"{s19[k]['damage_fail_pct']:.1f}"
        dh = rf"\textbf{{{sh4[k]['damage_fail_pct']:.1f}}}" if sh4[k]["damage_fail_pct"] == 0.0 else f"{sh4[k]['damage_fail_pct']:.1f}"
        t_ab.append(
            f"{lbl} & ${s19[k]['mean_f']:.2f}$ & ${s19[k]['mean_peak_f']:.2f}/{s19[k]['max_peak_f']:.2f}$ & "
            f"${s19[k]['mean_phys_curl']:.3f}$ & ${s19[k]['task_pass_pct']:.1f}/{s19[k]['safe_stop_pct']:.1f}$ & ${d19}$ & "
            f"${sh4[k]['mean_f']:.2f}$ & ${sh4[k]['mean_rms_zerr']:.2f}$ & ${dh}$ & {au} & {ec} \\\\"
        )
    t_ab += [
        r"\bottomrule",
        r"\multicolumn{11}{@{}p{0.98\linewidth}@{}}{\scriptsize $^\dagger$Average of per-scenario episode peak forces / global max peak across A--G. $^\ddagger$RMS Z-error averaged over non-spike offset scenarios (H1--H3).}",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    with open(os.path.join(DATA_DIR, "table_ral_ablation.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t_ab) + "\n")

    # 4. Supplementary per-scenario tables (A-G and H1-H4)
    def mk_supp(rows, cap, lbl):
        ls = [
            r"\begin{table*}[t]\centering", rf"\caption{{{cap}}}", rf"\label{{{lbl}}}",
            r"\footnotesize\setlength{\tabcolsep}{2.6pt}\renewcommand{\arraystretch}{1.12}",
            r"\begin{tabular}{@{}llcccccc@{}}\toprule",
            r"\textbf{ID} & \textbf{Scenario} & \textbf{\shortstack{Open-Loop $|F|$\\{[P/S/Q/D]}}} & \textbf{\shortstack{Adm.+L2 $|F|$\\{[P/S/Q/D]}}} & \textbf{\shortstack{GRU\\$|F|$ / $c_{\mathrm{proxy}}$}} & \textbf{\shortstack{V3 Full\\$|F|$ / $c_{\mathrm{proxy}}$}} & \textbf{\shortstack{V3 Z\\(mm)}} & \textbf{\shortstack{V3\\{[P/S/Q/D]}}} \\ \midrule",
        ]
        for r in rows:
            b, a, g, v = r["controllers"]["open_loop"], r["controllers"]["adm_l2"], r["controllers"]["v23_gru"], r["controllers"]["v3_full"]
            ls.append(
                f"{r['id']} & {compact_desc(r)} & ${b['mean_f']:.2f}$ [{psqd(b)}] & ${a['mean_f']:.2f}$ [{psqd(a)}] & "
                f"${g['mean_f']:.2f}\\pm{g['mean_f_sd']:.2f}$ / ${g['phys_curl']:.2f}$ & "
                f"${v['mean_f']:.2f}\\pm{v['mean_f_sd']:.2f}$ / ${v['phys_curl']:.2f}$ & "
                f"${v['rms_zerr']:.2f}\\pm{v['rms_zerr_sd']:.2f}$ & {psqd(v)} \\\\"
            )
        ls += [r"\bottomrule\end{tabular}\end{table*}"]
        return "\n".join(ls) + "\n"

    with open(os.path.join(DATA_DIR, "supp_canon_ag.tex"), "w", encoding="utf-8") as f:
        f.write(mk_supp(canon, "Supplementary Table S1: Per-Scenario Results on Canonical Benchmark A--G ($N=5$ Seeds)", "tab:s1"))
    with open(os.path.join(DATA_DIR, "supp_heldout_h.tex"), "w", encoding="utf-8") as f:
        f.write(mk_supp(held, "Supplementary Table S2: Per-Scenario Results on Held-Out Split H1--H4 ($N=5$ Seeds)", "tab:s2"))

    print("Generated RA-L Fig 4, Fig 5, main Table, and Supplementary Tables S1-S2!")


if __name__ == "__main__":
    main()
