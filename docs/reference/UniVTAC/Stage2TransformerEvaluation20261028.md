# Extend the existing Stage 2 evaluation with E100 / E192

The requested extension uses the same report directory:
`eval_result/stage2-transformer-3ckpt-10-20261027-0741/`.
Its original 24 completed cells (240 valid episodes) are retained. The new
16 cells add 160 valid episodes, bringing the student target to 400.
Previous `summary.json` and `results.md` are archived alongside the report
with `.before-extension-<timestamp>` suffixes.
Finished snapshots keep their manifest hashes and completed rollout metadata;
their checkpoint files need not remain on disk when appending new snapshots.

The two ModelScope files are pinned independently:

| File | Revision | SHA256 | Bytes |
| --- | --- | --- | ---: |
| epoch0100.ckpt | 084645fb7d5a986ee9b198db1ce399e43f942c9a | d50dd4d353669582eae9e78f72d5dabfb81b4362c56fd307563c5d106170f07c | 4840107598 |
| epoch0192_step416000.ckpt | bc83474bfa2ef2886c750fe4942ae84b66f96f47 | 75b3a1d4a96c2bd3cc45008c41ecb390846adb85cac81b773e38e58e015bf0d0 | 4840107598 |

The original `latest.ckpt` remains the previously evaluated E43 snapshot.
The new remote inventory is retained as `remote-manifest-20261028.json` in
the checkpoint bundle. The existing verification manifest is extended only
after each new file matches both size and SHA256.

`.runtime/extend_stage2_eval_20261028.py` downloads with curl's proxy explicitly
disabled (`--noproxy '*' --proxy ''`) and proxy environment variables removed.
Downloads use commit-specific HTTPS URLs and resumable `.part` files. Only
verified files appear under the bundle's `checkpoints/` directory.
Each then passes real-model strict EMA loading, full 100-step CPU sampling,
finite actions, exact seeded replay, reset/queue and mutable simulator-state
checks. Named epoch/step values are checked against checkpoint metadata.

The detached workflow execs the existing scheduler with `--resume --snapshots
epoch0100 epoch0192_step416000 --max-workers 4 --min-free-disk-gib 5`.
Only entirely idle GPUs qualify: no compute processes, at least 20000 MiB free
and at most 10% utilization. It does not enable shared-GPU evaluation.
Launches remain spaced by 90 seconds with eight CPU cores per worker and a
16-GiB RAM headroom gate. Low disk space postpones launches without discarding
the queue. Each incomplete cell can receive up to three recovery attempts;
progress timeouts are excluded and replaced by later candidate seeds.

Evaluation settings remain EMA, full sensors, FP32, 100 DDPM steps, eight
tasks, ten valid episodes each, `demo`, environment seeds starting at 1000000,
and diffusion seed equal to 1000000 plus environment seed. Videos retain the
existing task configuration. Actual seeds, exceptions, commands and artifact
locations remain in `summary.json` and per-run metadata.

The table now displays historical E300/E400/E600 teacher counts recovered
from the final 2026-10-22 conversation report. `teacher-history.json` records
the source path, message timestamp, per-task counts and original protocol.
Those teachers used 30 episodes per task starting at seed 2000000. They are
not paired with the student evaluations and are excluded from student progress
and totals. Their original simulation artifacts were deleted in the authorized
2026-10-26 cleanup; the historical report is the retained evidence.

The `avg` row is the equal-weight mean task success rate. A student's final
average is displayed only after all eight tasks complete; pending cells never
become zero-success scores.

Runtime state is in `extension-workflow.json` / `extension-runner.log` until
the scheduler starts, then in `summary.json`. These files must be checked before
claiming downloads, checks or rollouts have finished.
