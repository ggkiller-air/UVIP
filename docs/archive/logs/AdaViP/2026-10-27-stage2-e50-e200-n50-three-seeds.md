# Stage2 E50/E200 n50, three paired seeds

- Closed the previous n10 queue at90/90 tasks /900 rollouts. Its last MLP
  E300 Ball Sorting task had already exited0 with10/10 successes at step240;
  the coordinator incorrectly required exactly500 executed steps. Corrected
  validation to accept early completion only when every environment succeeded
  within the500-step limit. Tests retain rejection of incomplete truncation,
  zero/over-budget/noninteger horizons. Independently audited all90 raw rollout
  archives: finite actions, per-step successes/rewards and official scores
  agree; frozen source and embedding hashes unchanged. No new n10 rollouts.
  E300 Transformer and MLP macro means both37.78%. Final audit and results
  remain under the previous `stage2_t2_10ckpt_n10_steps500_20261026` run root.
- User selected Transformer/MLP epochs50 and200 for50 environments per task,
  three random seeds, and authorized all eight currently idle GPUs. Verified
  RTX3090 x8,24576MiB/card,2MiB used,0% utilization,no compute processes.
- New protocol: four models x nine tasks x three seeds =108 processes /5400
  rollouts, each max500steps,EMA,saved normalizer,full sensor input,T=2,
  eight-action chunks,100DDPMsteps,no videos. Seed pairs(environment/policy):
  (100000,42),(200000,43),(300000,44). Separate task/seed/model outputs; no
  pooling of this new data with the previous n10 results.
- Each task/seed first evaluates Transformer E50 as the reference; the other
  three checkpoints require bitwise-equal initial physical state and all
  initial sensor observations before their first action. Prior n10 snapshots
  of these four models matched across all27 corresponding task pairs.
- Reused the frozen inference snapshot and E500 embedding archive SHA256
  `c9d5239a48052e6d9c1c39066e84a019fa4dfcd5c102de95ef718ecdd944c1b7`.
  New generic coordinator integration simulation passed108 distinct jobs,
  one process/GPU,max8parallel,paired dependencies,seed forwarding,and exact
  three-seed mean/SD aggregation. Actual n50 metadata validation tests passed
  full-horizon/early-all-success acceptance and incomplete-truncation rejection.
- Detached coordinator PID14453. The first two actual formal batches act as
  capacity preflight; after both advance beyond step0, expand to all8GPUs,
  one process/card. Require18000MiB free before launch; cgroup launch guard
  48GiB and minimum disk headroom1GiB; bounded per-task timeout3600seconds.
  Transient CUDA OOM is deferred with120-second GPU backoff. Other failures
  stop new dispatch and retain existing results. No extra smoke episodes.
- Persistent root:
  `/data/wangzihao/outputs/manifeel/eval/stage2_t2_e50_e200_n50_3seeds_steps500_20261027/`.
  Saved plan/source hashes/checkpoint manifest/GPU snapshot/seed protocol.
  Live status,isolated logs/raw trajectories,CSV,JSON and Markdown results;
  final macro means and sample SD are computed across the three seed-level
  nine-task means only when all required task/seed jobs complete.

- Live verification at2026-10-27T01:08:12.971048+00:00: n50 capacity
  guard passed; all eight physical GPUs have one dispatched formal task,
  no failures. First two tasks advanced beyond step72/500; their sampled
  memory was about9.3GiB/card. Other cards were initializing their assigned
  n50 task assets. The queue now automatically fills each freed GPU.

- Completed108/108 jobs /5400rollouts at03:20:25UTC, no failures. Independent
  `analyze_completed.py` validates every raw rollout archive against official
  score/ever-success/first-success/reward, finite actions and no timeouts;
  rechecks all81 initial state/sensor pairs bitwise and frozen source/embedding
  hashes. No mismatches or early truncation. Saves`completion_analysis.json`.
- Macro(mean +/- evaluation-seed SD): Transformer50 44.00+/-2.50%, MLP50
  42.44+/-3.09%, Transformer200 44.22+/-0.80%, MLP200 45.85+/-1.34%.
  These are3evaluation seeds, not3training seeds. Both variants contain
  Utility/FiLM, so this is a fusion comparison, not a Utility ablation.
  Exploratory conditional paired slot bootstrap intervals for same-epoch
  fusion differences cross zero. MLP50->200 improvesSearch16.00->62.67%,
  while the other8task mean drops45.75->43.75%; retain9task official macro.
- Existing labelTeacher is Stage0 E500 EMA,n30macro33.33%,not a separately
  evaluated Stage1 series. Old/new sample protocols and training differ.
  MLP200Search ever-success94/150 vs final19/150; retain official metric and
  treat final-window values as diagnostics. Research interpretation, primary
  paper version links and proposed matched controls saved in`interpretation.md`
  under the run root. No additional GPU work or training started.

- Correction: a separate Stage1 v2 n10 rollout series was found outside the
  `eval/` directory, at
  `/data/wangzihao/outputs/manifeel/stage1_v2_teacher_batch32_rollout10_20261024/`.
  Its macro means E5/E10/E20/latest(E26) are5.56/6.67/15.56/10.00%.
  Distinguish these trained-weight policies from Stage0 E500 EMA labelTeacher;
  the earlier statement about no local Stage1 results was incomplete. Updated
  run interpretation. Current Stage2 logs contain only total gradient norm,
  not per-task gradient directions. No training/gradient-conflict probe started.
