# Corrected front-view three-task evaluation (2026-10-11)

- User requested all nine corrected checkpoints, initially 10 environments,
  and authorized all idle GPUs. RTX3090 GPUs3/4/6 were idle (2MiB/0%); other
  devices retained unrelated jobs. Used one task per GPU, staggered starts,
  four CPU threads per process. Host exposes72CPUs; cgroup memory limit64GiB,
  initially near the limit mostly from reclaimable file cache. No training,
  dataset download, or checkpoint changes.
- Audited all nine saved configs: `front`+right TacRGB+7D state, train/val
  batch8, training seed42, EMA+normalizer, fusion enabled, fusion HyperNet
  disabled,100 diffusion inference steps,2 observation steps/8 action steps.
  Peg Reorientation actions6D; Object Search/Ball Sorting7D.
- Initial preflights exposed missing `vision_key` in the saved encoder
  configs, while the local constructor defaults to `wrist`. Evaluation now
  supplies the unique non-tactile RGB key from the encoder's saved
  `shape_meta`, preserving explicit keys and rejecting ambiguity. No image
  renaming, architecture change, or non-strict weight loading. All three
  10-env8-step preflights passed; excluded from reported results.
- Completed nine500-step runs with saved EMA, normalizer and seed100000.
  SR is exclusively `test/mean_score`; checked all10 binary per-environment
  reward maxima against it for every run. All three pinned tasks have
 100000-step timeouts, so no timeout successes in this protocol.

  | Task | Epoch100 | Epoch200 | Epoch300 | Mean across epochs |
  | --- | ---: | ---: | ---: | ---: |
  | Peg Reorientation | 3/10 (30%) | 4/10 (40%) | 5/10 (50%) | 40.00% |
  | Object Search | 8/10 (80%) | 9/10 (90%) | 9/10 (90%) | 86.67% |
  | Ball Sorting | 4/10 (40%) | 7/10 (70%) | 5/10 (50%) | 53.33% |
  | Mean across tasks | 50.00% | 66.67% | 63.33% | 60.00% |

- Nine-checkpoint average60% (54 successes across90 environment rollouts).
  Epochs reuse the same evaluation seed, not independent seed repetitions;
  this is10-env preliminary screening, not the formal50-env benchmark.
  Canonical nine-task50-env table remains unchanged.
- Reproducible commands, launcher, saved/runtime configs, per-process logs,
  all `eval_log.json`, `results.csv`, `summary.json`, and `report.md`:
  `/data/wangzihao/outputs/manifeel/eval/1011_3correctedTask_batch8_n10_steps500_seed100000_20261011/`.
  Original failed preflights retained under `failed_before_vision_key_fix/`.
- Vision-key regression tests8 passed. Full suite:131 passed,1 skipped,
 3 failures from unavailable training datasets (`pih_quan_June06`,
  `sorting_quan_Aug8`), unrelated to evaluation. Future unit-only tests should
  set `CUDA_VISIBLE_DEVICES=''`: a pre-existing `fork_rng` test initializes
  all visible CUDA devices otherwise. Tracked whitespace check passed.
- Completed09:28:13UTC;09:28:39UTC snapshot shows GPUs3/4/6 returned2MiB/0%,
  original unrelated job PIDs retained, no OOM/kill, current memory PSI0.
