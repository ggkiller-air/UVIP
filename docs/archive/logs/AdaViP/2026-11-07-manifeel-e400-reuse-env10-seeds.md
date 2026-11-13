# ManiFeel E400 env100 with the original env10 seed pair

- User clarified the intended seed is the original env10 environment seed100000,
  with independent policy seed42. Nine tasks all use E400 EMA, env100 each,
  900 rollouts; no new checkpoint selection or taskwise model combination.
- Output: `/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/`.
  Reuse the validated E400/env100 source and copied training-matching embeddings;
  full input, saved normalizer, H16/To2/Ta8/DDPM100,500-step cap and no video.
- GPU0–3 were idle RTX3090/24GiB cards. Prior seed100002 diagnostic subset had
  completed all300 episodes: peg9/100, gear24/100, nut54/100. All prior results
  remain untouched. Unrelated GPUs4–7 remain occupied and excluded.
- Changed parallel environment count can alter initialization/noise draw layout.
  This is a new100-env run using the same seed pair, not an asserted extension
  of the original10 identical episodes. Do not supply env10 snapshots to the
  strict same-size pairing checker. Keep paired recorder enabled to save all100
  initial states, input hashes, per-step outcomes/actions and metric checks.
  First10 observation-hash comparison with old env10 is descriptive only.
- Report original env10, completed seed100001/env100 and this run separately;
  no per-task seed-max composition or cross-seed SD. Automatic heartbeat timeout,
  bounded retries and separate attempt logs are retained.
- Passed command-grid checks and result-validator tests rejecting wrong policy
  seed and env10 count. Coordinator launched four workers with at most one task
  per GPU; no repeated full-task preflight since this same E400/env100 runtime
  already completed all nine tasks.
