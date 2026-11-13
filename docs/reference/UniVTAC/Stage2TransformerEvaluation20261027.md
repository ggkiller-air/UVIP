# Stage 2 Transformer evaluation on this server

The requested run evaluates all three published job-392551 snapshots
(`epoch0010`, `epoch0020`, `latest`) on all eight tasks, with one seed group and
ten valid episodes per task and snapshot: 240 target rollouts. The existing
evaluator runs one environment at a time in each worker. No previous scores
are reused.

The checkout was fast-forwarded from `9f8ab3d` to `78a0b61`. Local server changes
were restored. The pre-update stash object is recorded in
`.runtime/backups/update-20261027/stash-ref`; that directory also contains the
tracked patch and a tar archive of all untracked files. Four formerly untracked
files now supplied by upstream use the new upstream versions: the deployment
adapter/config, its interface checks and `docs/MultitaskDPEvaluation.md`. Their
previous versions remain in the backup archive and stash.

The adapter retains the local `no_grad` simulator fix and independent episode
sampling generators. Stage 2 now forwards the optional generator through both
the initial Gaussian draw and each DDPM scheduler step, as Stage 0 already did.
These changes do not alter checkpoint parameters or inference schedules.
All 11 CPU deployment interface checks passed. Each real snapshot must also
pass strict EMA loading, finite full 100-step action prediction, queue/reset,
mutable simulator state and exact same-seed action replay on CPU before any
simulator worker can launch.

Checkpoints and original language companions are downloaded directly to
`checkpoints/20261027_Stage2Transformer_job392551/`. Snapshot sizes and SHA-256
values are checked against the saved ModelScope API inventory at revision
`a44502a1995fb618b86f1a0d6a3244990201f57d`; only verified files appear under
`checkpoints/` inside that bundle. `download-verification.json` records the
verified inventory.

Run directory: `eval_result/stage2-transformer-3ckpt-10-20261027-0741/`.
`eval_result/stage2-transformer-latest.txt` points to it.

- `workflow.json` tracks downloads, verification and real-model CPU preflight.
- `runner.log` contains workflow and scheduler events.
- `<snapshot>-preflight.json` records actual model validation and file hash.
- `summary.json` and `results.md` are updated every 15 seconds by the scheduler.
- `<snapshot>/<task>-simulator.log` records each simulation worker.
- Original episode metadata and videos remain under the existing
  `eval_result/multitask_dp/<task>/deploy/<timestamp>/` layout and are linked
  from `summary.json`.

Settings: EMA, full sensors, FP32, original 100 DDPM steps, `demo`, deployment
seed 0, environment seeds beginning at 1000000, diffusion generator seed equal
to 1000000 plus the environment seed. Each task receives the same bounded
candidate range 1000000–1000099; reset/runtime errors are excluded and retried
once, then later candidate seeds replace them. Actual evaluated and excluded
seeds are retained in the original metadata and summary. Replacements can make
valid seed subsets differ; scores are not claimed to use identical subsets.

The scheduler selects only entirely idle GPUs with at least 20000 MiB free and
at most 10% utilization. It runs at most two workers, spaces launches by 90
seconds, requires 16 GiB cgroup memory headroom and 30 GiB free disk, and uses
eight CPU cores per simulator. It never stops existing GPU jobs. Source hashes
and commands are recorded in its report. An incomplete task is not a completed
0% score. `insert_hole` and `insert_tube` follow the most recent eight-task DP
scope documented in `MultitaskDPServerEvaluation.md`.

The workflow is detached. Its PID is in `workflow.pid`/`launcher.pid`; after CPU
preflights the same process executes the scheduler and writes `scheduler.pid`.
Read the current JSON status before describing the evaluation as running or
finished. No success-rate result exists merely because the scheduler is queued.

All three downloads passed size/SHA-256 validation, and all three real-model
CPU preflights passed (nine finite executed actions per snapshot, full 100-step
sampling and exact replay). At 07:46 UTC the detached scheduler, PID 86427,
was alive with all 24 snapshot/task cells queued and no valid simulator episode
yet completed. All eight GPUs were occupied. Current state is always in
`summary.json`; this paragraph records the launch status only.

## Resume after disk guard, 11:42 UTC

At 10:04 UTC the original 30-GiB disk guard interrupted the queue with 30 valid
episodes complete. The evaluation artifacts occupied only 44 MiB at 11:40;
the filesystem-wide reduction in free space was not evaluation output growth.
The user requested completion and confirmed that videos should remain enabled.

The scheduler now supports metadata-based resume, preserving completed seeds
and snapshot identities. The old summary is archived before resuming. It fills
the three remaining `epoch0010/insert_HDMI` episodes starting at seed 1000007,
then the seven remaining `pull_out_key` episodes starting at 1000003, and the
pending cells; completed ten-episode cells are skipped. New attempt logs use
unique names, and combined scores retain all result directories.

The resumed command uses `--resume --gpus 6 --allow-shared-gpu --max-workers 1
--min-free-disk-gib 2`. GPU 6 had zero utilization and approximately 19 GiB free
despite an existing approximately 5-GiB allocation. The explicit GPU mode
requires at least 12000 MiB free and at most 10% utilization before launching;
it never terminates the existing allocation. Low disk space now delays new work
instead of destroying the queue. Videos retain `demo`'s `video_frequency: 2`.
The resumed PID is recorded in `resume-launcher.pid`, then `scheduler.pid`.

## Add GPU 7

When the user reported GPU 7 available, it had 24252 MiB free, zero utilization
and no compute processes. The queue was expanded to GPUs 6 and 7 with two
workers. Only the scheduler was replaced; the live GPU-6 simulator PID 174486
was kept running in its separate process group and adopted by the new scheduler.
`--resume --adopt-workers` preserves its current attempt, completed seed counts,
videos and CPU affinity while assigning a different pending task to GPU 7.
