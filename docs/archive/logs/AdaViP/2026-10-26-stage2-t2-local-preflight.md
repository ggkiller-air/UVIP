# Local Stage2 Transformer / MLP evaluation preflight

- Fast-forwarded local `main` from `7660250` to `origin/main` at
  `d78e75cf61e15e0993d206f781a72f4166f28819`. Preserved the existing paired
  evaluation, independent generator and successful-process teardown changes.
  Resolved the evaluator's option-forwarding conflict by retaining both the
  upstream `--config` and local paired-audit options. Updated the existing
  task-exit test fixture for the new `check_only` argument.
- Existing edits were backed up under the run root's `local_backup/` and in
  a named Git stash. Untracked local source/assets were left intact. Pinned
  submodule revisions are unchanged; no training or third-party edits.
- Strictly restored both actual archived epoch300 EMA checkpoints with saved
  normalizers and automatic architecture detection on CPU. Both have saved
  next epoch 301, global step 612000, stage C, and T=2. Transformer/MLP parameter
  counts: 314041736 / 313973384. No Teacher, dataset or Utility labels loaded.
- Selected the frozen Teacher E500 release `task_embeddings.npz` explicitly:
  SHA256 `c9d5239a48052e6d9c1c39066e84a019fa4dfcd5c102de95ef718ecdd944c1b7`.
  The local task-embedding cache differs by at most 1.1920928955078125e-7 in
  its float32 vectors; retained the released archive for reproducibility.
- GPU inventory: eight RTX3090 cards, 24576 MiB each. Physical GPU3 and GPU6
  were idle at 4 MiB / 0%; other cards had unrelated allocations. Used only
  GPU3 and left unrelated jobs untouched. High disk I/O pressure delayed
  Python/library startup. Initial 180-second camera check timed out during
  imports. After libraries loaded, the camera test rendered and accessed all
  100 GPU frames and printed `diagnostic_complete`, then exited 139 during
  native teardown. The existing evaluation entrypoint's successful-task
  flush/`os._exit(0)` handling remains necessary on this host.
- Both real policy smokes succeeded with exit code 0 and complete JSON
  reports: `power_plug_insertion`, epoch300 EMA, device `cuda:3`, 2 environments,
  max_steps=10, no visualization, environment seed100000, policy seed42,
  full sensor input, saved 100 diffusion steps. Their short-horizon mean
  scores were 0.0; these are execution checks, not benchmark estimates.
  No nine-task or multi-epoch rollout evaluation was launched.
- Focused tests: 36 passed. Full CPU suite: 242 passed, 1 skipped, 3 failed;
  failures are training-launcher dataset checks for absent `pih_quan_June06`
  (two tests) and `sorting_quan_Aug8` (one test), unrelated to Stage2 evaluation.
  Shell syntax and `git diff --check` passed. GPU3 returned to 5 MiB / 0%.
- Logs, strict-load and smoke reports, embedding audit, and GPU snapshots:
  `/data/wangzihao/outputs/manifeel/stage2_t2_main_preflight_20261026/`.
