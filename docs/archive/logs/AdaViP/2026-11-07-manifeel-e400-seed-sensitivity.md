# ManiFeel E400 exploratory seed sensitivity

- User requested a new seed only for low-performing tasks while retaining a
  single checkpoint. Fixed E400 EMA throughout; no taskwise checkpoint combination.
- At selection time, eight tasks were complete and bulb_installation was still
  running. Selected the three completed tasks whose decline versus E400 env10
  was at least10pp: peg_insertion30→19, gear_assembly40→20,
  nut_bolt_assembly60→46. The subset was fixed before new-seed outcomes.
- New environment and dedicated policy RNG seed100002; env100 per task,300
  new rollouts. Both randomness sources change, so this does not isolate their
  separate effects. Native protocol, weights and normalizer remain unchanged.
- Output: `/data/wangzihao/outputs/manifeel_uvip_e400_seed100002_subset_env100_20261107/`.
  Reuse the validated frozen E400 runtime and paired audit against Stage1's
  seed100002 initial states and observations. GPUs1–3 were idle RTX3090/24GiB;
  GPU0's original bulb task and unrelated GPUs4–7 were left untouched.
- Retain all original seed100001 results and failures. Report both seeds side by
  side; these post-hoc selected tasks are a diagnostic subset, not a replacement
  nine-task benchmark built from per-task seed maxima. Normal failures count;
  incomplete process attempts alone may resume under the existing bounded watchdog.
- Checked task grid, seed arguments, same-seed reference paths, GPU isolation,
  and comparison report before launching three workers. The original bulb task
  subsequently completed55/100, giving the full E400 seed100001 score420/900
  (46.67%) versus same-seed Stage1 377/900 (41.89%).
