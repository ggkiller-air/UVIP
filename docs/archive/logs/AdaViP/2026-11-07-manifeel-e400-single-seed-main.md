# ManiFeel E400 single-seed main evaluation

- User explicitly selected one E400 checkpoint for all nine tasks and one
  evaluation seed with env100 per task, 900 rollouts total. Do not use the
  provisional taskwise checkpoint combination or launch three seeds.
- Environment and independent policy RNG seed: 100001, matching retained
  Stage1 E50 EMA env100 results. Keep historical three-seed statistics separate.
- Runtime: `/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/`.
  Frozen custom source copied from the validated November 6 selection runtime;
  pinned third-party dependencies remain shared. Retain Stage2's training-matching
  task embeddings, full input, normalizer, EMA, H16/To2/Ta8/DDPM100, 500-step limit,
  official `test/mean_score`, and no video.
- GPUs0–3 were idle RTX3090 24GiB cards; GPUs4–7 had unrelated jobs and remain
  untouched. The first real env100 task gates parallel expansion to four workers.
  Every task requires bitwise initial physical-state and sensor-input pairing
  against the corresponding Stage1 seed100001 reference before executing actions.
- Added finite-action checks and atomic per-eight-step heartbeats only in this
  run's private recorder. Watchdog: 30-minute startup, 20-minute step inactivity,
  four-hour task runtime, at most three attempts with unchanged seed and weights.
  Completed results and policy failures are retained; incomplete attempts have
  separate directories. No checkpoint or initial-state selection from test scores.
- Passed grid/command checks and outcome validation checks including wrong-seed
  and initial-state-mismatch rejection. Coordinator launched; peg_insertion's
  100 initial physical states and all initial sensor inputs matched the historical
  Stage1 reference bitwise. Finite actions advanced beyond40steps at about14GiB
  GPU memory. Full completion of this first task still gates parallel expansion.
  The same-seed Stage1 baseline is377/900 (41.89%); retain the historical three-seed
  41.74%±1.34 separately. Live status and results are in the runtime directory
  and the appended section of `/root/Project/UVIP/docs/archive/reports/Rollout_results.md`.
