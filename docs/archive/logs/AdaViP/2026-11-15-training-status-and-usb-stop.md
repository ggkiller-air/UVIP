# Training status and USB cancellation

- Checked at 2026-11-15 17:20 CST. User requested stopping the remaining single-task runs and checking the other two trainers.
- Cancelled USB all-input dropout5/10/20 jobs493874/493875/493876 with `scancel`; `sacct` confirms CANCELLED by2116 at17:18:43. Existing run files/checkpoints were not deleted. USB paper jobs493868--493871 and dense-checkpoint jobs502497/502498/502500/502501 had already completed; USB all-input0%493873 had failed at17:12:38 before this action.
- Final user queue contains only two GPU training jobs, plus CPU-only interactive allocation499100. L1 dropout5%502615 runs onserver09; E_MLP493741 runs onserver39. Both training logs advanced during the check and their trainer processes are present.
- L1: completed E198/1000, entering E199, step220600. Epoch198 training action loss0.0104948313, compared with E1000.0153136317 and E1500.0125194169; throughput277.50samples/s, epoch267.98s. Fixed snapshots throughE150 plus rollinglatest are present; E200 is not yet reached. GPU snapshot H200,28737/143771MiB,38%compute.
- E_MLP: completed E403/600, entering E404, step822540. Epoch403 training action loss0.0045296086, compared with E2000.0098342770 and E3000.0067420544; throughput204.85samples/s. PermanentE400 and rollinglatest checkpoints are present. GPU snapshot H200,23015/143771MiB,67%compute.
- Rough remaining compute time: E_MLP18h, L161--64h, excluding queue/requeue delays. Both frozen launch wrappers have checkpoint/requeue handling for48h allocation limits. Training loss is not rollout success evidence.
