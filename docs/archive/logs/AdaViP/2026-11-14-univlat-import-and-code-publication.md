# Uni-VLaT import and current training code

- User requested publication to `ggkiller-air/UVIP` and explicitly included
  Uni-VLaT. Imported 2,204 source/configuration files under
  `integrations/Uni-VLaT`, based on upstream commit
  `a73246022ad4d7b87dcdbc38345e94dd262305c6` plus local GR00T native/taconly,
  archived-Teacher scoring, and UVIP Student changes. Preserved upstream
  licenses and the twelve originally tracked Franka XML/license files.
- Moved the independent Git metadata to
  `.local/legacy-worktrees/Uni-VLaT.git`, retaining its original history and
  worktree association. The import is regular source, not a submodule;
  publication targets UVIP only. Updated workspace navigation, source
  provenance, and required-source checks. Training snapshots, datasets,
  checkpoints, external environments, and active uploads are unchanged.
- Included the existing USB native DP dropout implementation and launchers,
  E_MLP fusion control, passive GPU memory floor, associated tests and logs.
- AdaViP full CPU suite: 509 passed, 6 skipped, 5 existing Transformer warnings,
  290.50 seconds. Uni-VLaT UVIP/pretrained/taconly/prediction tests: 30 passed,
  28 dependency warnings, 157.24 seconds. Release unit tests: 8 passed.
- Uni-VLaT source verifier passes for 2,202 source entries plus its two
  manifests, including 58 shell scripts. Updated source manifests retain
  prior upstream digests for modified source. Imported upstream whitespace
  is preserved; newly changed source lines pass whitespace checks.
- Workspace source entries: 7/7. Dependencies remain 7/10: existing H200
  cuRobo and two IsaacLab installations are absent. No GPU simulation or
  training was launched for publication. Validation evidence is local under
  `.local/push-validation-20261114/`.
