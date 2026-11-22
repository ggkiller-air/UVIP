# ManiFeel eight-task single-task DP and UVIP A–D

The experiment root is `/data/wangzihao/experiments/manifeel/eight_tasks_drop05_20261121`.
The eight reference epochs and actual dataset contracts are in `evidence/native_inputs.json`.
The native DP uses image dropout 0.05, batch 8, seed 42, FP32/EMA, AdamW at 8e-5,
500 warmup updates and a 1000-epoch cosine schedule. The first job stops at the selected
reference epoch. The continuation restores the entire training state from the fixed
checkpoint and stops at twice the reference epoch. Both retain every tenth epoch.
Reference and continuation outputs have separate directories. Their external DP archive is shared.

Every task uses one camera, right TacRGB and robot state. Ball Sorting, Object Search
and Peg Reorientation use the front camera. The other five use wrist. All use the
native action width, official native sequence sampling, the USB split/50-demo cap and
whole-store normalizer. The three front-camera bindings follow the exploration, blind
insertion and sorting views in the ManiFeel Appendix F experiment settings.

The fixed teacher starts K64 signed utility generation and independently enables B and D.
A and C consume the finished label receipt. A–D share the same complete native training
windows and EMA ResNet initialization, with fresh action heads. A/C normalize utility by
the task's drop05 training-window RMS and use the first epoch for predictor warmup.
All four request independent H200 allocations, save every ten epochs, and stop at E300
on their own 1000-epoch schedules. Archives are under
`/data/wangzihao/archives/manifeel_drop05/eight_tasks_drop05_20261121`.

The frozen training snapshot is under `source`. Updated quota-aware submission code is under
`runtime`. Slurm accepted preflights 558590–558597, reference jobs 558598–558605 and
the first three label jobs 558606–558608. At 22:32 CST the preflights were pending for
priority. Both accounts returned QOSMaxSubmitJobPerUserLimit. The dispatcher runs in the
existing CPU allocation 553235 with CPU batch job 558624 as fallback, using a shared
flock and a per-job receipt registry. It refreshes every minute and exits after Slurm
accepts all 64 jobs. See `dispatch_status.json` and `submissions.json` for live counts,
exceptions, accepted IDs and dependencies.

All 37 focused tests passed, including 6D/7D native masking, exact training continuation,
task bindings, stage-two routing and resuming a quota-limited submission. The initial
repository-wide ManiFeel-environment test run had 556 passes, 6 skips and 3 SimpleTouch
failures due to an unavailable Torch Dynamo setting. All 7 SimpleTouch tests passed
in their dedicated environment. Logs are in `evidence`.


## Recovery on November 22

The labels for Peg Reorientation have exactly zero visual utility across all 6,214 training
windows and 101 held-out windows. The training-only tactile RMS is 0.02232505. A and C now
use a unit divisor for an all-zero training column. Other columns keep their original RMS.
The real label/config checks passed for A and C, and the 11 focused configuration and
submission tests passed. The original source manifest is preserved. The recovery snapshot
under `runtime/recovery_source` has its own verified manifest.

New H200 jobs use short private directories in `/dev/shm` for worker sockets. Failed label
jobs resume committed K64 shards on the regular training account. Nut/bolt job 564029
passed the worker transfer check and advanced beyond its previous 704 windows. The previous
submission registry is in `evidence/submissions-before-recovery-20261122.json`.
The recovery submitter retries quota-limited submissions and updates `submissions.json`
and `dispatch_status.json`. The 23:06 snapshot of 589 periodic checkpoints with archive
paths is in `evidence/checkpoint-inventory-20261122.csv`.


## Revised Stage 2 stop and evaluation selection on November 22

Stage 2 A–D now stop at E200 on the original 1000-epoch cosine schedule. Both submitted
execution paths and the repository entry point use this limit. The previous run entry
points and manifests are under `evidence/stage2-e200`. Both revised source manifests
passed verification, and all 12 focused tests passed. Resume retains the checkpoint's run name
for compatibility with the scientific configuration check.

Bulb B and D already had verified E200 snapshots at global step 288800. Both jobs exited
successfully after saving their live state. The E200 completion receipts record when
the new target was adopted. Nut/bolt B and D saved at global steps 258106 and 278941
and requeued with their existing job IDs; both resume checkpoints passed the protocol check.
The 13 Stage 2 runs already completed at E300 retain their historical completion records.

The evaluation and ModelScope proposal selects the task's fixed DP teacher and Stage 2
E30, E50, E100, E150 and E200 for each variant. At 23:19 CST, 7 teacher and 83 Stage 2 files
were available. The 168-row local plan at `evidence/stage2-e200/evaluation-checkpoints.csv`
records availability, local paths and proposed remote paths. Verification covered archive
sizes, serialized tensor metadata, EMA, normalizer, epoch and task/teacher binding.
