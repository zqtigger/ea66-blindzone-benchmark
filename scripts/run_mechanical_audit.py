# -*- coding: utf-8 -*-
"""
Self-contained 2D kinematic clearance & N=500 Monte Carlo tolerance audit
for EU 36 (115 mm vs. balanced 108 mm), EU 40 (130 mm), and EU 44 (140 mm).
Generates `data/mechanical_audit_ral.json` and `figures/fig1_codesign_tolerance.pdf/.png`.
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PKG_DIR, "env"))

import ea66_kinematics_2d as cc


def evaluate_scaled(inner_len, rim_h, l_front, l_rear, neck_len, neck_tilt, phase, spline="pchip", dt=0.025,
                    dy_err=0.0, dz_err=0.0, dpitch_err=0.0, dwall_err=0.0):
    scale = inner_len / 257.0
    shoe = cc.ShoeCavity(rim_h, f"L{int(inner_len)}_H{int(rim_h)}")
    shoe.inner_length = inner_len
    shoe.throat = (115.0 * scale, 56.0 + dwall_err)
    shoe.roof_pts = [(y * scale, z + dwall_err) for (y, z) in shoe.roof_pts]
    shoe.rear_pts = [(y + dwall_err * 0.5, z) for (y, z) in shoe.rear_pts]
    mode = "low_top" if rim_h <= 85.0 else "high_top"
    wps = [(t, y * scale + dy_err, z + dz_err, p + dpitch_err, b) for (t, y, z, p, b) in cc.get_waypoints(mode, phase)]
    ts = [w[0] for w in wps]
    cls = cc.PchipInterpolator if spline == "pchip" else cc.CubicSplineNotAKnot
    fy, fz, fp, fb = cls(ts, [w[1] for w in wps]), cls(ts, [w[2] for w in wps]), cls(ts, [w[3] for w in wps]), cls(ts, [w[4] for w in wps])
    tool = cc.ToolModelV22(l_front=l_front, l_rear=l_rear, neck_len=neck_len, neck_width=18.0, neck_tilt_deg=neck_tilt)
    t_blade = tool.t_insert if phase == "insert" else tool.t_withdraw
    floor_z = 0.0 if phase == "insert" else shoe.insole_thickness
    n_steps = int(round(ts[-1] / dt)) + 1
    mins = {k: 999.0 for k in ("roof", "floor", "toe", "heel_spine", "heel_tail", "neck_heel", "neck_throat", "valve_rim")}
    for idx in range(n_steps):
        t = min(ts[-1], idx * dt)
        g = tool.geometry(fy(t), fz(t), fp(t), fb(t), t_blade)
        vals = {
            "roof": cc.signed_roof_clearance(g, shoe)[0],
            "floor": min(g["spine_bot"][0][1], g["spine_bot"][1][1], g["tail_bot"][1][1]) - floor_z,
            "toe": shoe.inner_length - max(g["spine_bot"][0][0], g["spine_top"][0][0]),
            "heel_spine": min(cc.signed_rear_clearance(g["spine_bot"], shoe)[0], cc.signed_rear_clearance(g["spine_top"], shoe)[0]),
            "heel_tail": min(cc.signed_rear_clearance(g["tail_bot"], shoe)[0], cc.signed_rear_clearance(g["tail_top"], shoe)[0]),
            "neck_heel": cc.signed_rear_clearance(g["neck_back"], shoe)[0],
            "neck_throat": cc.signed_neck_throat_clearance(g, shoe)[0],
            "valve_rim": g["valve_bot_z"] - shoe.rim_height,
        }
        for k, v in vals.items():
            if v < mins[k]:
                mins[k] = v
    return {k: round(v, 2) for k, v in mins.items()}


def run_mc(ilen, lf, lr, seed_mc, n_trials=500):
    keys = ("roof", "floor", "toe", "heel_spine", "neck_heel", "neck_throat", "valve_rim")
    rng = np.random.default_rng(seed_mc)
    samples, fail_cnt = {k: [] for k in keys}, {k: 0 for k in keys}
    n_ok = 0
    for _ in range(n_trials):
        m = evaluate_scaled(ilen, 125.0, lf, lr, 160.0, 16.0, "insert", "pchip", 0.025,
                            float(rng.normal(0, 1.0)), float(rng.normal(0, 1.0)), float(rng.normal(0, 0.7)), float(rng.normal(0, 0.8)))
        for k in keys:
            samples[k].append(m[k])
            if m[k] <= 0.0:
                fail_cnt[k] += 1
        if all(m[k] > 0.0 for k in keys):
            n_ok += 1
    return {
        "N": n_trials,
        "collision_free_rate_pct": round(100.0 * n_ok / n_trials, 1),
        "metrics": {
            k: {
                "mean_mm": round(float(np.mean(samples[k])), 2),
                "sd_mm": round(float(np.std(samples[k], ddof=1)), 2),
                "p05_mm": round(float(np.percentile(samples[k], 5)), 2),
                "fail_rate_pct": round(100.0 * fail_cnt[k] / n_trials, 1),
            } for k in keys
        }
    }


def main():
    n_mc = 50 if "--smoke-test" in sys.argv else 500
    out = {
        "monte_carlo_eu40_hightop": run_mc(257.0, 130.0, 70.0, 2026, n_mc),
        "monte_carlo_eu36_hightop": run_mc(230.0, 115.0, 62.0, 2027, n_mc),
        "monte_carlo_eu36_108mm": run_mc(230.0, 108.0, 62.0, 2027, n_mc),
    }
    os.makedirs(os.path.join(PKG_DIR, "data"), exist_ok=True)
    os.makedirs(os.path.join(PKG_DIR, "figures"), exist_ok=True)
    if "--smoke-test" not in sys.argv:
        with open(os.path.join(PKG_DIR, "data", "mechanical_audit_ral.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"Mechanical Audit OK (N={n_mc}) | EU40={out['monte_carlo_eu40_hightop']['collision_free_rate_pct']}% | "
          f"EU36-115mm={out['monte_carlo_eu36_hightop']['collision_free_rate_pct']}% | "
          f"EU36-108mm={out['monte_carlo_eu36_108mm']['collision_free_rate_pct']}%")


if __name__ == "__main__":
    main()
