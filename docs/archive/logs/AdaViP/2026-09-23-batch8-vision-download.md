# Batch-8 vision checkpoint download (2026-09-23)

- Downloaded the ModelScope subtree
  `0923_BaselineCkeck/batch8_vision` directly with all proxy variables unset.
- Stored three checkpoints (epochs 100, 200, and 300) under
  `checkpoints/0923_BaselineCkeck/batch8_vision`.
- Verified each local file against the remote byte size: 4,619,235,856 bytes
  per checkpoint, 13,857,707,568 bytes total. No `.incomplete` files remain.
- Download log:
  `/data/wangzihao/outputs/manifeel/download_logs/0923_BaselineCkeck_batch8_vision.log`.

## Power Plug evaluation

- Evaluated epochs 100, 200, and 300 directly on physical RTX 3090 GPUs 3,
  4, and 6, respectively. A one-environment, eight-step preflight passed on
  GPU 3 before the formal runs.
- Protocol: Power Plug Insertion, `vision_wrist`, 10 environments per
  checkpoint, 500 maximum steps, no videos, and test seed 100000.
- Explicit simulator success results: epoch 100 = 5/10 (0.50), epoch 200 =
  5/10 (0.50), and epoch 300 = 4/10 (0.40); aggregate = 14/30 (0.466667).
- Results and separate process logs are under
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_batch8_vision_power_plug_n10_steps500_seed100000`.

## Epoch-200 50-environment evaluation

- Ran a 50-environment, eight-step capacity preflight and the formal
  50-environment evaluation on physical GPU 4. Both completed without OOM;
  steady rollout memory use was approximately 8.1 GiB.
- Protocol otherwise matched the 10-environment evaluation: Power Plug
  Insertion, `vision_wrist`, 500 maximum steps, no videos, and test seed
  100000.
- The final-info-window diagnostic reported 18/50 (0.36), which can miss
  earlier task success. The benchmark `test/mean_score` was 22/50 (0.44)
  under the 500-step rollout and 100000-step simulator timeout. Use the
  benchmark field for comparisons; see `docs/manifeel_benchmark_results.md`.
- Results are under
  `/data/wangzihao/outputs/manifeel/eval/0923_BaselineCkeck_batch8_vision_epoch200_power_plug_n50_steps500_seed100000`.
