# USB DP early checkpoint series

- User requested four fresh runs: paper/all inputs × 0%/5% missing-input
  dropout. Preserve the original 1000-epoch learning-rate schedule, save every
  10 epochs, and finish after epoch 100. Existing eight USB jobs are untouched.
- Original four matching runs already have epoch100 checkpoints, but no
  epoch10–90 snapshots. New runs start from seed42 initialization; they do not
  resume the older runs. Scientific configs match the original runs exactly
  after excluding runtime/output/resume fields: batch8, upstream DP, the same
  data split, normalizer, optimizer, EMA and 500-update cosine warmup.
- Added `runtime.stop_after_epochs` independently of scheduler `num_epochs`.
  Epoch100 is saved and archived before `COMPLETE.json`; normal completion
  does not create `SAFE_STOP.json` or trigger requeue. Scheduler interruption
  still saves the batch cursor and requeues, continuing toward the absolute
  epoch100 stop. Retain epoch10/20/…/100 plus latest; copy every periodic
  checkpoint outside the active run directory.
- Frozen source: 2286 files under
  `/data/wangzihao/experiments/manifeel/usb_native_dp_dense10_stop100_20261115_002725/source`.
  This copies the previous frozen source and changes only the runtime/launch
  code and tests plus the already-established passive GPU memory floor.
  Original source and preflight hashes were not modified.
- Runs, configs, registry, scheduler receipts and test evidence are under the
  same experiment root (`runs/`, `evidence/`). Archives target
  `/data/wangzihao/archives/manifeel_usb/usb_native_dp_dense10_stop100_20261115_002725/`.
  Expected checkpoint storage including external copies is approximately
  550 GB; the shared filesystem reported 618 TB available before submission.
- Submitted two overload GPU preflights, paper502496 and all502499. Formal
  jobs use yangyc/user_wangzihao and depend on their matching same-source
  preflight: paper0%=502497, paper5%=502498, all0%=502500, all5%=502501.
  Each job requests one H200,16CPUs,128GiB on gpu,gpux, with per-run lock and
  explicit srun CPU allocation. Formal walltime is48h (queried partition
  maxima100h/48h), Requeue=1. Passive VRAM floor targets16%, checked every60s.
- Submission verification: all four formal jobs PENDING/Dependency; both
  GPU preflights PENDING. Existing eight USB jobs remain RUNNING. GPU startup
  checks and full-model preflight will run after allocation; no new training
  progress is claimed at submission.
- Focused CPU checks:21passed. New tests cover all four layout/rate cells,
  unchanged weights/EMA/scheduler versus an equal-length prefix of the
  1000-epoch run, the cosine schedule beyond warmup, permanent snapshots and
  external copies, clean epoch-boundary stopping, and resuming a stopped run.
  Config dry-run verified exactly four fresh formal runs and two preflights.
- Full frozen-source regression:514passed,6skipped,5existing Transformer
  warnings in275.48s. Evidence: `evidence/pytest.log`; source SHA256 checks and
  all six scheduler submission receipts passed. At final handoff the two
  preflights remain PENDING/Priority and four formal jobs PENDING/Dependency.

## Follow-up while submitting L1 dropout5

- Paper preflight502496 passed; formal502497/502498 started. Both use the
  intended1000-epoch schedule and100-epoch stop; fresh VRAM telemetry exceeds16%.
- All preflight502499 was scheduler-preempted at00:40:38, not a model failure.
  Preserved the interrupted attempt in `runs/smoke/all_preempted_502499`,
  requeued the same job with fresh preflight output, and reset the afterok
  dependencies of502500/502501. Source hashes and original eight jobs remain
  unchanged. See the November15L1dropout05 log and `evidence/preflight_requeue_502499.json`.
