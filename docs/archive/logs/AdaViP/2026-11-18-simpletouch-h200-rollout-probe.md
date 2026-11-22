# SimpleTouch / UniVTAC H200 feasibility probe

- User requested one bounded overload feasibility attempt, keeping the six
  SimpleTouch training tasks unchanged and stopping if simulation failed.
- Training array525683 remained running. Around13:11CST, task action updates
  were3425/3232/2900/3036/3261/2630 of20000. Measured throughput was
  0.0426–0.0503updates/s: roughly96–111hours remaining without queue/restart
  delays. Effective batch64 uses microbatch2 and32 accumulation passes.
  All six official20k teacher directories exist under
  `/public/home/wangzihao/checkpoints/simpletouch/`; prior download verification
  is recorded in the November17 preparation log.
- Submitted job532693: overload account/QOS, gpu,gpux, one H200,8CPUs,64GiB,
  15-minute allocation; camera subprocess bounded to360seconds. Scheduler
  assigned server13 physical GPU1, visible logical0, UUID
  `GPU-99c2eeff-7137-8916-a621-b3ff30a8570e`, driver580.95.05. Initial GPU use
  was0MiB/0%, with no compute processes. Explicitly set Requeue=0 after
  submission because the scheduler initially reported Requeue=1.
- Reused isolated Isaac Sim4.5 camera prerequisite test. The complete
  IsaacLab/TacEx/cuRobo task runtime is not installed on this H200 workspace;
  gate renderer feasibility before undertaking that installation. The camera
  test creates no checkpoint policy and is not a tactile/closed-loop score.
- Vulkan enumeration succeeded and advertised ray-tracing extensions, but
  this did not establish usable rendering. Kit continued past extension
  registry connection/shared-lock warnings, then at64.8seconds reported
  `VkResult: ERROR_DEVICE_LOST`, GPU crash and segmentation fault inside
  `SimulationApp.__init__`. No `simulation_app_started`, valid camera frame,
  or diagnostic completion was produced. Camera subprocess status139;
  Slurm recorded FAILED,11:0, elapsed1m55s.
- Stopped after this single attempt; no checkpoint rollout or tactile task
  initialization started. This demonstrates failure on this allocation/runtime,
  not proof that every H200/runtime combination is impossible. The passive
  memory floor recorded16.2–16.7%occupancy and a final `released` event.
  Existing training jobs, frozen sources, and environments were left unchanged.
- Reproducible scripts, GPU/process inventory, training snapshot, full camera
  log and result receipt:
  `/data/wangzihao/outputs/simpletouch_h200_probe_20261118/`.
