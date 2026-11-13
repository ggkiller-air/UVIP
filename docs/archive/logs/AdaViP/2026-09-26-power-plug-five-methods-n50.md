# Power Plug five-method corrected 50-environment evaluation (2026-09-26)

- Evaluated `checkpoints/batch8_tactile/baseline/latest_epoch{100,200,300}.ckpt`
  plus epochs 100/200/300 for each of the four `0926/dp_power_plug_*`
  variants (CS Fusion, Hyper ResNet Fusion, Hyper ResNet No Fusion, ResNet
  Fusion): 15 checkpoints in total. Five 50-environment/eight-step capacity
  preflights passed before the formal runs.
- Formal protocol: saved EMA policy, `scripts/manifeel/eval_single_task_checkpoint.py`
  with `--n-test 50 --n-test-vis 0 --max-steps 500 --test-start-seed 100000`.
  Physical RTX 3090 GPUs 1/2/3/4/6 respectively ran baseline/CS/Hyper
  Fusion/Hyper No Fusion/ResNet Fusion, with one process per GPU and epochs
  sequential per method. The occupied GPUs 0/5/7 were untouched; the five
  selected GPUs returned to 2 MiB afterward. For CS Fusion, `--diagnostic`
  also saved 500-step per-environment success traces.
- This historical table uses the local full-info, episode-ever
  `test/success_rate` as a **diagnostic**; the ManiFeel benchmark reporting
  field for this 500-step protocol is `test/mean_score`, not this table's
  info-derived field. All 15 `eval_log.json` files agree with 50 per-environment
  diagnostic outcomes each. The CS
  rates additionally match independently recomputed full-episode traces.
  `Avg` is the arithmetic mean of the three checkpoint rates, equivalent to
  the displayed total successes divided by 150, but the three evaluations
  reuse the same start seed and are **not 150 independent trials**.

  | Method | Epoch 100 | Epoch 200 | Epoch 300 | Avg |
  | --- | ---: | ---: | ---: | ---: |
  | TacRGB baseline | 25/50 (50%) | 32/50 (64%) | 29/50 (58%) | 86/150 (57.33%) |
  | CS Fusion | 2/50 (4%) | 3/50 (6%) | 7/50 (14%) | 12/150 (8.00%) |
  | Hyper ResNet Fusion | 33/50 (66%) | 33/50 (66%) | 31/50 (62%) | 97/150 (64.67%) |
  | Hyper ResNet No Fusion | 30/50 (60%) | 33/50 (66%) | 35/50 (70%) | 98/150 (65.33%) |
  | ResNet Fusion | 26/50 (52%) | 27/50 (54%) | 29/50 (58%) | 82/150 (54.67%) |

- For CS Fusion, the incorrect final-eight-step window would yield
  0/50, 1/50, and 4/50 for epochs 100/200/300 instead of the corrected
  2/50, 3/50, and 7/50. The 15 corrected results and individual process logs
  are under
  `/data/wangzihao/outputs/manifeel/eval/batch8_power_plug_5methods_n50_steps500_seed100000_20260926/{formal,logs}`.
