# Administrator-required GPU memory occupancy

- User confirmed an administrator email requiring more than 15% VRAM occupancy
  per allocated GPU, and authorized passive memory buffers for all current GPU
  jobs. The rule and reusable implementation are recorded in the home AGENTS.md.
- Audited all 11 running GPU jobs (17 H200s). The eight USB jobs
  493868/493869/493870/493871/493873/493874/493875/493876 used only 6.3% or 10%;
  E_MLP 493741 used 11.8%. GR00T jobs 493248/493249 each used about 32% on all
  four cards. Interactive allocation 451363 is CPU-only and was excluded.
- Added `scripts/manifeel/gpu_memory_floor.py`: target 16%, 60-second checks,
  256-MiB zero-filled byte chunks, only enough to fill the shortfall, hysteresis,
  eight-GiB free headroom, and buffer release when training memory grows.
  Buffers live in separate processes, outside the model/optimizer/RNG/checkpoints.
  Explicit CUDA device counts prevent attaching to an unexpected allocation;
  file locks prevent duplicate buffers. SIGTERM releases the allocations.
- Existing jobs use `srun --jobid --overlap --exact` inside their original
  allocations. A CPU-only supervisor on mgmtserver02 follows this explicit job
  list and reattaches after requeue; Slurm cleans up holders at allocation end.
  It is independent of the CPU interactive allocation's expiry. No training
  was restarted, no new GPU allocation was requested, and frozen source plus
  same-source smoke gates remain unchanged. Both ManiFeel source manifests
  passed complete SHA256 verification after deployment.
- Future USB and E_MLP launch scripts start the holder automatically and clean
  it up on exit. The holder also checks its batch parent PID. These repository
  changes are for future snapshots, not edits to the running frozen snapshots.
- Independent nvidia-smi verification: paper USB 23237/143771 MiB (16.16%),
  all-input USB 23217/143771 MiB (16.15%), E_MLP 23013/143771 MiB (16.01%).
  GR00T cards remain above 32%, with zero supplemental tensor buffer.
  All eight USB train-step counters advanced after attachment; E_MLP continues
  emitting training metrics. All 11 jobs remain RUNNING.
- Nine focused resource-bound tests passed; both shell launchers pass bash -n.
  A duplicate attachment to 493874 exited on the existing lock without allocating
  another buffer. Full regression: 509 passed, 6 skipped, 5 existing Transformer
  warnings in 378.46 seconds; evidence is in `pytest.log` under the directory below.
- Persistent supervisor, explicit jobs manifest, per-job JSON status and logs,
  independent GPU audit, and before/after training counters:
  `/data/wangzihao/experiments/gpu_memory_floor_20261114/`.
