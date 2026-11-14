# Current training code and standalone Uni-VLaT publication

- Final user instruction: publish Uni-VLaT independently on its new `uvip`
  branch so the robot computer can clone it without the UVIP monorepo.
  The earlier import in `ea43d1e` is removed from UVIP's current tree by a
  follow-up commit; shared main history is not rewritten. The local source
  stays at `integrations/Uni-VLaT` with its independent Git metadata restored
  and is excluded from UVIP tracking.
- Standalone base: `a73246022ad4d7b87dcdbc38345e94dd262305c6` in
  `shutongliu-dev/Uni-VLaT`. The `uvip` branch includes local GR00T
  native/taconly, archived-Teacher scoring, and UVIP Student changes.
  Existing licenses and all 2,204 source/configuration files are retained.
  Training snapshots, datasets, checkpoints, environments, and active uploads
  are unchanged.
- Included the existing USB native DP dropout implementation and launchers,
  E_MLP fusion control, passive GPU memory floor, associated tests and logs.
- AdaViP full CPU suite: 509 passed, 6 skipped, 5 existing Transformer warnings,
  290.50 seconds. Uni-VLaT UVIP/pretrained/taconly/prediction tests: 30 passed,
  28 dependency warnings, 157.24 seconds. Release unit tests: 8 passed.
- Uni-VLaT source verifier passes for 2,202 source entries plus its two
  manifests, including 58 shell scripts. Updated source manifests retain
  prior upstream digests for modified source. Imported upstream whitespace
  is preserved; newly changed source lines pass whitespace checks.
- UVIP workspace source checks retain their original six entries. Dependencies
  remain 7/10: existing H200
  cuRobo and two IsaacLab installations are absent. No GPU simulation or
  training was launched for publication. Validation evidence is local under
  `.local/push-validation-20261114/`.
