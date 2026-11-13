# ModelScope 0926 checkpoint download and evaluation preflight (2026-09-26)

- With HTTP/SOCKS proxy variables unset, downloaded `ggkiller/multi-fm@master`
  matching `0926/*/checkpoints/*.ckpt` to `checkpoints/0926` using
  `modelscope download --local-dir checkpoints --max-workers 5`. Download log:
  `/data/wangzihao/outputs/manifeel/download_logs/multi-fm_0926.log`.
- Compared the remote ModelScope listing with local files: all 15 checkpoint
  paths and byte sizes match (83,392,289,982 bytes total); no extra or
  `.incomplete` files remain. The five runs each have epochs 100/200/300:
  `dp_ball_sorting_cs_fusion`, `dp_power_plug_cs_fusion`,
  `dp_power_plug_hyper_resnet_fusion`,
  `dp_power_plug_hyper_resnet_no_fusion`, and
  `dp_power_plug_resnet_fusion` (all `batch8_ep400_seed42`).
- Before attempting evaluation, RTX 3090 GPUs 1/2/3/4/6 were idle at 2 MiB
  each; GPUs 0/5/7 had other processes and were not used. The user explicitly
  authorized all idle GPUs. An epoch-100 hyper-resnet no-fusion preflight
  (`n_test=1`, `max_steps=8`, GPU 1) stopped during Hydra policy construction:
  `ModuleNotFoundError: adavip.manifeel.hyper_resnet_obs_encoder`. Log:
  `/data/wangzihao/outputs/manifeel/eval/0926_preflight_hyper_no_fusion_n1_steps8.log`.
- The embedded configs also require the absent modules
  `adavip.manifeel.resnet_fusion_obs_encoder` and
  `adavip.manifeel.cs_fusion_obs_encoder`. Neither the local repository nor
  the ModelScope 0926 subtree supplies their source. Two other epoch-100
  preflight loads were stopped before simulation to avoid needless disk I/O;
  no `eval_log.json` or success-rate measurements were produced. Do not
  substitute a guessed encoder or claim a score without a completed rollout.
  For completed formal runs, `test/mean_score` is the benchmark field; see
  `docs/manifeel_benchmark_results.md`.
- Once the exact training-time encoder implementations are available, use
  `scripts/manifeel/eval_single_task_checkpoint.py` with `--n-test 10`,
  `--max-steps 500`, `--n-test-vis 0`, and `--test-start-seed 100000` on
  available physical GPUs. Its full-info wrapper computes per-environment
  episode-ever `test/success_rate`, not the truncated final observation window.

## Post-pull full-episode evaluation

- After pull at `2a3cce3`, all three required encoders were present. Five
  capacity preflights (`n_test=10`, eight steps) passed on physical RTX 3090
  GPUs 1/2/3/4/6; occupied GPUs 0/5/7 were left alone. Ball Sorting's first
  preflight generated its SDF cache. All GPUs used returned to 2 MiB afterward.
- Evaluated all 15 checkpoints with the saved EMA policy, 10 environments,
  500 simulator steps, seed 100000, and no videos. One model series ran per
  GPU, with separate logs per epoch. Results and complete process logs:
  `/data/wangzihao/outputs/manifeel/eval/0926_batch8_n10_steps500_seed100000_20260926/{formal,logs}`.
  Table values are corrected **episode-ever successes / 10**:

  | Model (`batch8_ep400_seed42`) | Epoch 100 | Epoch 200 | Epoch 300 |
  | --- | ---: | ---: | ---: |
  | Ball Sorting CS Fusion | 1/10 | 3/10 | 5/10 |
  | Power Plug CS Fusion | 3/10 | 1/10 | 2/10 |
  | Power Plug Hyper ResNet Fusion | 9/10 | 8/10 | 8/10 |
  | Power Plug Hyper ResNet No Fusion | 7/10 | 7/10 | 8/10 |
  | Power Plug ResNet Fusion | 5/10 | 5/10 | 6/10 |

- Every `eval_log.json` is present; the corrected `test/success_rate` agrees
  with 10 per-environment outcomes for each checkpoint. For both CS models,
  independently checked all 500 per-step simulator success traces against
  the runner SR. The old final-eight-step metric would count Ball Sorting
  epochs 200/300 as 2/10 and 4/10 (instead of 3/10 and 5/10), and Power
  Plug CS Fusion epochs 100/300 as 2/10 and 1/10 (instead of 3/10 and 2/10).
  These info-derived `test/success_rate` values are diagnostic; report
  `test/mean_score` for the ManiFeel benchmark under this 500-step protocol.
  Epochs reuse the same evaluation seed and are not independent trials.
- Updated the local diagnostic recorder to accept CS Fusion's lack of a
  HyperNet, permitting independent trace verification without editing pinned
  dependencies. Focused diagnostic/protocol tests: `29 passed`. A broader
  targeted test invocation had `15 passed, 1 failed`: the unrelated Ball
  Sorting **training** launcher dry-run requires an unavailable local
  `sorting_quan_Aug8` dataset; evaluation needs no demonstration dataset.
