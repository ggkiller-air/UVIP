# Power Plug vision baseline evaluation (2026-09-22)

- Downloaded the seven checkpoints from ModelScope path
  `0923_BaselineCkeck/vision` into
  `checkpoints/0923_BaselineCkeck/vision`; their combined size is
  32,334,700,464 bytes and no incomplete files remain.
- Evaluation protocol: Power Plug Insertion, upstream `vision_wrist` policy,
  10 environments per checkpoint, 500 maximum steps, no videos, and fixed
  test seed 100000.
- Ran directly on the approved physical RTX 3090 devices 1, 3, 4, and 6.
  Policy, PhysX, and graphics used the same physical device ordinal. A one-env,
  eight-step preflight passed before the formal runs.
- Original info-derived `test/success_rate` diagnostic results: 100=0.10,
  200=0.40, 300=0.20, 400=0.10, 600=0.40, 800=0.10, and 1000=0.30;
  aggregate 16/70 (0.228571). The original runner retains only the final
  info window; these are **not** the ManiFeel benchmark `test/mean_score`
  values (see `docs/manifeel_benchmark_results.md`).
- The epoch-1000 checkpoint retained CUDA tensor location metadata for GPU 0.
  Its first load failed before rollout because GPU 0 was occupied. The local
  evaluator now maps every checkpoint to CPU before moving the policy to the
  selected GPU; the identical epoch-1000 evaluation then completed on GPU 4.
- Results and per-environment success values are under
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_vision_power_plug_n10_steps500_seed100000`.

## 100-environment evaluation for epochs 100 and 200

- Repeated the same Power Plug `vision_wrist` protocol with 100 environments,
  500 maximum steps, no videos, and test seed 100000. A 100-environment,
  eight-step capacity preflight passed before the formal runs.
- Epoch 100 ran on physical GPU 1 with a final-window diagnostic of 14/100
  (0.14). Epoch 200 ran on physical GPU 3 with a final-window diagnostic of
  29/100 (0.29). Neither is the benchmark `mean_score` for that run.
- Both RTX 3090 processes used approximately 12 GiB at peak observed steady
  state and completed without an out-of-memory error. GPUs 1 and 3 returned to
  2 MiB and 0% utilization after evaluation.
- Results are under
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_vision_power_plug_n100_steps500_seed100000`.
