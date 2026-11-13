# UniVTAC evaluation protocol

User-confirmed default for future UniVTAC evaluations:

- Evaluate each task on 100 consecutive environment seeds, one policy episode per seed. Default seed range: 1000000–1000099. This is 100 total episodes per task, not 100 complete evaluation repetitions or 100 episodes at each seed.
- Use the same environment seed list for models being compared. Keep checkpoint selection fixed before the comparison. A different seed range or evaluation count must be explicitly identified; preserve historical results with their original settings.
- Follow the native task reset, success, early-stop and action-limit semantics. Do not implement the default as repeatedly resetting a single seed, or as a vectorized100-env evaluation unless that implementation is separately verified and requested.
- Retain the first valid outcome at each seed, including failures. Resume interrupted infrastructure runs at unfinished seeds; do not replace valid failures by more favorable reruns.
- Keep training seeds, environment seeds, policy randomness and checkpoint-selection data distinct in reports. Same environment seed IDs do not guarantee identical cross-GPU physics or policy noise.

For FTP-1 and FTP-1+UViP, the current shared runtime is the published FTP-1 source pinned to `89fa681d6c014cce28300946b7526db808e0b1c1`, IsaacSim4.5 / IsaacLab2.1.1, native `eval_ftp1.py` and `contact.yml`. Use one worker per task,100 episodes in one process unless interrupted, with no added diffusion seed override. Preserve official RGB and task-selected cameras, mix actions, H32,10 denoising steps, first20 temporal ensemble K=.01. Native action limits: lift_bottle500; the other five FTP-1 tasks300. Keep the documented headless scene-query and initialization compatibility guards. These model-specific settings do not replace the native inference settings of other UniVTAC policy architectures.

The published batch script defaults to100 episodes; this is not proof of the actual paper trial count. Original checkpoints are the six task-specific step19999 releases. Current UViP selection is EMA: insert_hole4k; insert_tube/pull_out_key10k; lift_bottle/lift_can/put_bottle_in_shelf5k.

The previously completed UViP independent validation is393/600=65.50%, using seeds1000010–1000109 and five20-episode processes per task. Preserve it. The new common-seed range1000000–1000099 includes10 seeds previously used in checkpoint selection, so the paired reevaluation is not fully held-out validation.

Queue and provenance are recorded in [the overnight launch log](../../archive/logs/AdaViP/2026-11-07-ftp1-official-env100-overnight.md) and [the UViP paired reevaluation log](../../archive/logs/AdaViP/2026-11-07-ftp1-uvip-paired-env100.md). Live results are linked from `/root/Project/UVIP/docs/archive/reports/Rollout_results_summary.md`.
