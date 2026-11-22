# SimpleTouch + UVIP six-task preparation

User authorized all six tasks together, each with labels then Stage2, and exactly
one predictor-only warmup epoch. Budget selected: effective batch64 and20,000
additional action updates per task; warmup uses135/148/240/144/159/230updates
for insert_hole/insert_tube/lift_bottle/lift_can/pull_out_key/put_bottle_in_shelf.
Full contract: [training reference](../../../reference/AdaViP/simpletouch_uvip_training.md).

- Native source pinned to `PIER-Lab/SimpleTouch@5f670844a5d24cbf09081ae204872914c139e88d`.
  Teacher release pinned to `cyang203912/SimpleTouch@cc81ca3776e062ab0d3310ba971f56ddf454cbe0`.
- Added native RGB/task-camera data adapter, exact P/L prompt spans, identity
  V/T FiLM, action-expert rank16 LoRA, paired action-loss labels, native future
  tactile auxiliary loss, strict raw/EMA loader, resumable epoch cursor and
  checkpoints. Native action loss retains32dimensions and repeat-tail semantics.
- One warmup epoch only updates predictor. Save permanent warmup and every1k
  action updates; rolling latest every100global updates. Retain raw/EMA, optimizer,
  LR clock, cursor/RNG, config and dependency identities. Archive warmup and
  5k/10k/15k/20k outside the active run. Frozen Teacher is a separate dependency.
- CPU verification: seven targeted tests pass; six real native data batches,
  task camera masks and P/L spans pass. All300episodes/67340anchors inspected;
  independently recomputed mean/std/q01/q99 match published state/action stats.
  Compile, shell syntax and diff-whitespace checks passed. This is not GPU
  loss/sampling/backprop validation.
- Source frozen under
  `/public/home/wangzihao/checkpoints/simpletouch_uvip_20261117/source`:
  357files; manifest SHA256
  `dd1775fe78c2c1f9eb4e2038587a17125005af2ce7b3b417778319ba6f883c0d`.
  Six configs and registry live in that run root; Python/runtime versions recorded.
- Existing FTP environment unchanged. SimpleTouch uses an import overlay for
  OmegaConf and a standalone native-model import path; Ray scheduling is unused.
  Timm1.0.27 is reused from the existing advanced overlay (upstream recipe pins
  1.0.19). Native-model parity and cache checks must pass on this recorded runtime.
- Downloads ongoing at this log entry. Native flock on shared storage returned
  ENOLCK; the single HF downloader uses exclusive soft locks in a separate namespace.
  Curl transfer, mirror and direct routes were checked; current Xet download is slow.
  Six teacher payloads total about95GB, plus T3. Download PID3233633, log
  `/public/home/wangzihao/logs/simpletouch_uvip/download_assets_xet.log`.
- CPU coordinator PID3283270 waits for DOWNLOAD_COMPLETE, then reruns frozen CPU
  checks and data audit. It submits an overload GPU-preflight array, followed by
  a yangyc/user_wangzihao array with afterok dependency on all six preflights.
  Each formal task runs labels → official future-T3 cache → warmup → Stage2.
  Native loss/full sampling identity, real future loss, gradients and restore are
  mandatory GPU gates. Slurm arrays usegpu,gpux, one H200/task, explicit8CPUs,
  refreshed common time limit, per-task lock, continuation and16%VRAM floor.
- At recording time **no GPU job, labels or Stage2 training has started**.
  `coordinator.json`/`jobs.json` in the run root are the authoritative subsequent
  status. Existing training job513918 and interactive499100 were not altered.

## Direct domestic mirror switch

- User requested AiFastHub. Its documented HF endpoint is
  `https://aifasthub.com` (the `/hf-mirror` path returns404). Disable proxy
  variables for this downloader only. Mirror revision/config match the pinned
  official release; a16MiB weight range exactly matches the existing official
  partial file. Initial range benchmark was3.9MB/s.
- Replaced the Xet download (which exited with response-body I/O error) with
  resumable curl, three parallel transfers, pinned model and T3 revisions,
  published size/LFS SHA256 checks, and an atomic completion receipt.
  T3 revision: `e1a16123575eb26e789cf0129ced6f3ba081f2ed`.
  Both T3 files have now passed SHA256 validation. First33.3seconds of actual
  concurrent transfers averaged81.84MB/s aggregate; this is a measured window,
  not a guaranteed sustained rate.
- Active downloader PID305615; log
  `/public/home/wangzihao/logs/simpletouch_uvip/download_assets_mirror.log`.
  Restarted the frozen coordinator as PID561378, watching305615. Current
  phase is `waiting_for_verified_assets`; GPU training has not started.
  Frozen training source and its manifest remain unchanged. Only the live
  asset downloader was updated; the existing preflight/label/training chain
  remains in place. The prior PIDs above are historical.

## Download complete; launcher lock repair

- All six teachers and both T3 weights completed and passed size/SHA256
  validation. Frozen CPU checks and data audit passed; coordinator submitted
  preflight525333 and dependent formal525334.
- First GPU preflight on server27 H200 failed before model execution because
  the memory-floor helper's shared-storage flock returned ENOLCK. Added an
  optional node-local lock directory to the live helper. Runtime launcher
  `launch_v2/task.sbatch` uses `/dev/shm` only for this ephemeral lock; logs
  and status remain persistent. The frozen357-file training source still
  passes its original manifest. Runtime launcher/helper hashes are recorded
  separately in `launch_v2/sha256.json`.
- Cancelled the old arrays (including task1 that requeued during cancellation).
  Replacement preflight525358 and formal525359 retain the original accounts,
  resource requests and afterok gate. Current scheduling reason is
  `MaxGRESPerAccount`; labels/Stage2 have not started. Nine memory-floor
  tests, shell syntax and diff checks pass; repaired GPU startup still awaits
  allocation. `jobs_launch_v1.json` preserves old submission identities.

## Continued monitoring and second source snapshot

- User requested checks every10minutes, stopping once long training is running.
  Replacement GPU attempts verified the16%VRAM floor, then exposed two earlier
  startup issues: the package shim omitted native `resolve_pi0_config`, and
  the main shell flock also returned ENOLCK on one node. No labels or training
  were produced by those attempts.
- The adapter now executes the exact upstream resolver function from its AST
  without loading the unused Ray factory. All six released configurations
  resolve successfully. The main run lock uses atomic shared-directory creation;
  a remaining lock fails closed for inspection. Memory-floor locks stay node-local.
  All16targeted tests pass.
- Cancelled525358/525359 and retained the old frozen snapshot and failure logs.
  Fresh immutable source/configs live under
  `/public/home/wangzihao/checkpoints/simpletouch_uvip_20261117_v2`.
  New preflight525420 gates formal525421; hyperparameters and data are unchanged.
  The old root has `superseded_by.json`. Current monitor settings live in the
  new root's `monitor.json`. No GPU parity gate has passed yet.

- At12:34 all six v2 GPU preflights had passed exact initial action-loss and
  complete Euler/deployment sampling checks, then failed the future-training
  comparison (maximum action-MSE absolute difference6.7e-6). The reference used
  online joint current+future T3 encoding while production uses online current
  plus cached future. Preflight now compares the actual cached-future contract,
  retaining zero tolerances and recording joint-vs-online T3 differences.
- Also found the native future-cache writer uses flock. The standalone utility
  wrapper replaces only its lock context with an atomic shared directory lock;
  native numeric code and cache identities remain unchanged. Cross-process
  contention and exception cleanup passed on the shared filesystem.
- v3 was prepared but never submitted. Active snapshot is now
  `/public/home/wangzihao/checkpoints/simpletouch_uvip_20261117_v4`:
  preflight525475, dependent formal525476. Old snapshots remain immutable.
 16targeted tests passed before the cache-lock-only addition. Read-only monitor
  writes snapshots every600seconds; active root is recorded in
  `/public/home/wangzihao/logs/simpletouch_uvip/active_run.txt`.

- v4 action loss passed exactly on all six tasks; future-loss parity still
  failed. Bounded diagnostic525621 found standalone native/UVIP results exactly
  equal with and without gradients. Full-sequence trace525643 reproduced a
  PyTorch RoPE recompilation-limit fallback and a differing future prediction.
  Diagnostic525648 raised Dynamo limits to64/512, then passed the complete
  insert_hole preflight: future prediction max difference0, exact future loss
  0.02508724294602871, finite gradient norm0.04231453, exact checkpoint restore,
  microbatch2, peak allocated VRAM15.77GB. T3 joint-vs-online max difference
  was0.0078125. Masked-out cache tokens can differ and are not numerical evidence
  of changed valid predictions.
- The adapter now fixes compiler limits64/512 and records them in preflight
  receipts. No tolerance was relaxed. v4 formal525476 was cancelled before
  starting; v5 is being frozen for the six-task rerun.
- v5 source identity is
  `87e7386ac9095ada00a23f561cee722e5282c37a13b487179d07c10387ecbb34`.
 16tests pass. Active preflight525682 gates formal525683. At13:18,
  insert_hole/insert_tube/lift_bottle/put_bottle_in_shelf passed all GPU gates;
  lift_can/pull_out_key were still running. Formal training remained pending.
- At13:28 all six525682elements completed successfully with all strict GPU
  gates passed. Formal525683 has no remaining dependency and is waiting on
  `AssocGrpGRES` for yangyc/user_wangzihao. No labels/Stage2 updates yet.
- At14:58 formal525683tasks0-4 are running and generating finite labels;
  task5 (put_bottle_in_shelf) still waits on account GPU quota. Latest label
  counts:5524/8578,5444/9427,4404/15334,4404/9172,2564/10164.
  No formal-worker traceback found. Active memory-floor heartbeats were
  verified at16.1–16.8%VRAM. Stage2 has not started yet. The600second monitor
  continues, with full status snapshots in v5 `monitor_history.jsonl`.

## Long training verified; monitoring stopped (2026-11-18)

- All six formal525683array elements are RUNNING in Stage2. All labels and
  future caches completed; exactly one predictor warmup epoch completed for
  every task. At13:04CST latest logged action steps were3405/3212/2900/3016/
  3241/2630 for the usual six-task order, toward20,000updates each.
- Loaded every latest checkpoint successfully on CPU. Raw/EMA tensors are
  finite, optimizer state is present, warmup/update counters and configs match,
  all reached1kperiodic checkpoints are retained, and each warmup checkpoint
  has an external archive copy. Live loss/gradient values are finite and GPU
  memory-floor heartbeats show16.1–16.2%occupancy.
- Verification receipt: v5 `long_training_verified.json`. Per user stop
  condition, terminated only the read-only monitoring processPID3966447;
  all six training jobs and their memory-floor helpers remain running.
  v5 `monitor.json` records this completed monitoring phase. Full600second
  monitoring history is retained.

## Stage2 restart repair (2026-11-19)

Array 525683 elements 1, 4 and 5 picked up a previous memory holder's
released status on restart. Element 2 exited with ENOTEMPTY during Triton
compilation on shared storage. The revised launcher uses a fresh status
directory and a private node-local compiler cache on every attempt, and
addresses the individual array element when requesting requeue.

Submitted replacement array 545121 for indices 1, 2, 4 and 5 from
v5/slurm/resume_525683.sbatch against the original verified source snapshot.
Loaded all four latest checkpoints on CPU and checked their training identities
and optimizer state. Respective action steps were 7052, 6854, 7362 and 7402.
Slurm initially reported AssocGrpGRES for the replacements. Original elements
0 and 3 continued running on server44.
