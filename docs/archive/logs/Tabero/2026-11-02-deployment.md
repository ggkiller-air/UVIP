Functional work completed on 2026-11-02. Read [部署报告](../../reports/Tabero/rtx_deployment_20261102.md) first.

Both single-env task0 firm and gentle naturally succeeded: 146steps/15chunks and140steps/14chunks. Sensor minicase_k09 test340steps passed, all4videos decode340frames. Both13D action traces and raw forces finite;32real policy requests H50x13 finite. Effective dualGPU NVML1Hz peaks modelGPU3=8493MiB, simGPU4=5542MiB. No single-card24GB test. All219sourcefiles verified against pinnedHF revisions (LFS SHA256/GitblobSHA1).

Sources/checkouts/envs/patches and all artifacts are linked from [部署报告](../../reports/Tabero/rtx_deployment_20261102.md) and reports/final_validation.json. Simulation is Sim5.0 / Lab2.2 plus recorded v2.3 helper/API backports, with actual minicase contact binding/k0.9. Do not call this paperTable3 protocol or claim fullsubset benchmark statistics.

Policy server remains at127.0.0.1:18018, containerPID2684335/NVML hostPID856118/GPU UUID314c3eb5-4863-710c-d137-168ad9c462d0. All simulation processes exited; GPU4 returned2MiB. Start_policy.sh is a restart entrypoint with new policy-record directory.

Important remaining message: valid headless runs each log carb.glinterop.plugin GLInteropContext::init:carb::windowing is not available. Actual VulkanRGB/tactile and both episodes pass, but zeroError-log condition is not met; report explicitly retains it. NoOOM/CUDA/RTXexecution crash in validruns.

CameraReplicator teardown previously hung; old own tests overlapped, rawGPU4peak15329MiB is excluded fromsingle-envacceptance. Thoseprocesses were killed after artifacts flushed. Finalsingleenvsmoke androllouts use TABERO_FAST_EXIT after full completion+artifactflush, releasesGPU cleanly. Existing GPU jobs all preserved.

Old bootstrap details archived in [初始部署日志](2026-11-02-bootstrap.md).

Remote updated at 2026-11-02T15:23:10.504039+00:00: Tabero origin fetch/push now https://github.com/ggkiller-air/Tabero.git. Remote main verified at f57f147c4abd0c223186878ff595e4a0089c0fbe, matching local HEAD. Working tree and compatibility patches preserved. No pull or push performed. See reports/remote_change.json.

Pushed deployment fixes to https://github.com/ggkiller-air/Tabero main at 27d8d7e70ddf16b1e50c5db80adf74912a304a53; GitHub acknowledged HEAD -> main, working tree clean. 63 focused CPU tests passed. Portable Lab/VTLA companion patches and docs/RTX_DEPLOYMENT.md included. See reports/main_push.json.
