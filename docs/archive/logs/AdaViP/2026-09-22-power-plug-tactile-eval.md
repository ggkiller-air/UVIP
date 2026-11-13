# Power Plug tactile baseline evaluation (2026-09-22)

- Downloaded all seven TacRGB and seven TacFF checkpoints from ModelScope
  `0923_BaselineCkeck/{tacrgb,tacff}` with proxy variables unset. TacRGB totals
  36,875,582,672 bytes and TacFF totals 36,875,581,200 bytes; no incomplete
  files remain.
- Checkpoint metadata confirms `isaacgym_config_power_plug.yaml`, dataset
  `plug_quan_Aug02`, and run names `dp_power_plug_tacrgb_seed42` and
  `dp_power_plug_tacff_seed42`.
- Evaluation protocol: 10 environments per checkpoint, 500 maximum steps, no
  videos, and fixed test seed 100000. One-environment, eight-step preflights
  passed for both modalities before formal evaluation.
- TacRGB final-window, info-derived diagnostic: 100=0.10, 200=0.30, 300=0.30, 400=0.20, 600=0.10,
  800=0.40, and 1000=0.30. Aggregate: 17/70 (0.242857).
- TacFF final-window, info-derived diagnostic: 100=0.20, 200=0.20, 300=0.20, 400=0.20, 600=0.30,
  800=0.40, and 1000=0.40. Aggregate: 19/70 (0.271429).
- These historical `test/success_rate` diagnostics are **not** the ManiFeel
  benchmark `test/mean_score`; see `docs/manifeel_benchmark_results.md`.
- Formal runs used approved physical RTX 3090 devices 1, 3, 4, and 6, with
  policy, PhysX, and graphics on the same physical ordinal. All four GPUs were
  released after evaluation.
- Per-checkpoint results are under
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_tacrgb_power_plug_n10_steps500_seed100000`
  and
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_tacff_power_plug_n10_steps500_seed100000`.
