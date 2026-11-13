# ManiFeel E400 saved-rollout failure audit

- User authorized diagnosis of declining scores. CPU-only analysis of retained artifacts; no new simulation, checkpoint selection, or protocol changes.
- Output: `/data/wangzihao/outputs/manifeel_e400_failure_audit_20261107/` (`analyze.py`, `report.py`, `audit.json`, `REPORT.md`, PNG/PDF success curves).
- Rechecked all900 same-seed Stage1/E400 initial states and initial sensor hashes: bitwise identical. Simulator YAML differences are device IDs only. Checkpoint inference config differs only in intended Stage2 class/strategy/utility scales. Embedding task IDs/text identical; max float difference1.1920929e-7.
- Checked27 task batches /2700 episodes /1.35M environment steps: finite actions,500steps, no simulator timeout, official score agrees with per-step success/reward. Independently reconstructed success from saved geometry using each pinned task's formula, including ball sorting's Z-distance lower bound: zero mismatches.
- Same-seed Stage1→E400:377→420 success.165 gained,122 lost. Nut and bulb net+59; other seven net−16. Regressions are heterogeneous, not an across-task gain.
- In paired lost peg/USB/power cases, median final geometric gap remains20.18/18.28/37.21mm outside success; last100-step EE net movement1.50/2.34/2.16mm. Supports limited late progress, does not establish contact jam/force or model mechanism. Power E400 success count plateaus20 at300steps; no later recovery through500.
- Latest full E400 env100 with environment100000/policy42 completed388/900=43.11%. Updated root summary; preserve both seeds and original env10 selection separately. Drop32 vs prior run,28 from bulb/reorientation/ball. Both environment and policy seeds changed; causal contributions not separable.
- Runtime batch attention source uses batch_first and per-environment tokens; no batch-equivalence experiment performed. Fixed-seed env10/env100 initial hashes differ; same integers do not preserve episode trajectories or diffusion draws.
- Limits: retained per-step poses/actions/success suffice for behavioral timing, not contact force/video/internal utility attribution. No claim of overfitting or a confirmed implementation defect.
