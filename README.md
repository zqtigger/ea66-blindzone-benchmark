# Safety-Layered Co-Design and Simulation Benchmark for Blind-Zone Mixed-Collar Insole Insertion

Self-contained reproduction package for the IEEE RA-L submission. Zero external repository dependencies.

## Package Contents
- `env/ea66_mujoco_scene.py`: Standalone MuJoCo 4.2.0 procedural `MjSpec` builder (mixed-collar shoe cavity, constant-force expansion fixture, 130/70/160 mm segmented end-effector, and two-segment articulated insole; pure `mujoco`, no GUI/studio dependencies).
- `env/ea66_fair_env.py`: Zero-oracle-leakage closed-loop environment wrapper (23 scenarios: A--G canonical + H1--H4 held-out) and frozen wrench--hysteresis curling proxy evaluator (`c_proxy`).
- `env/ea66_kinematics_2d.py`: Pure-Python 1:1 mm 2D cross-section geometry and Fritsch--Carlson PCHIP clearance engine.
- `scripts/run_mechanical_audit.py`: Runs EU 36 (115 mm vs. balanced 108 mm), EU 40 (130 mm), and EU 44 (140 mm) $N=500$ Monte Carlo tolerance audits.
- `scripts/train_and_eval_ral.py`: Disjoint train/val/test PyTorch training, validation-set post-hoc temperature scaling, and the 920-episode benchmark (8 controllers $\times$ 23 scenarios $\times$ 5 disjoint seeds).
- `scripts/generate_ral_figs_and_tables.py`: Auto-generates Figs. 4--5, main Table II, and Supplementary Tables S1--S2 directly from `data/ral_unified_results.json`.
- `data/`: Frozen JSON sources (`mechanical_audit_ral.json`, `vision_audit.json`, `ral_unified_results.json`) backing all figures and tables.

## Quick Verification & Full Reproduction
```bash
pip install -r requirements.txt

# 1. Fast end-to-end smoke test (~10 s): verifies MuJoCo scene, PyTorch V3.0, and Adm.+L2
python scripts/run_mechanical_audit.py --smoke-test
python scripts/train_and_eval_ral.py --smoke-test
python scripts/generate_ral_figs_and_tables.py

# 2. Full reproduction (N=500 Monte Carlo + 920-episode benchmark, ~8 min on 4-thread CPU)
python scripts/run_mechanical_audit.py
python scripts/train_and_eval_ral.py
python scripts/generate_ral_figs_and_tables.py
```

## License
Released under the MIT License upon acceptance.
