# Physical checkpoint collection and 50-env evaluation (2026-10-11)

- Corrected the earlier symlink organization: downloaded retained sources
  directly from ModelScope revision
  `4e8380b8a329d8e36eaef1e5509d728dee59a9df`, materialized all27 files,
  and verified every source SHA-256 while copying. The collection itself
  and all checkpoint entries are regular directories/files, with no aliases.
  `checkpoints/` now contains only `hypernet_Resnet_fusion/` and
  `power_plugin_methods/`; the protected latter inventory is unchanged.
- Fresh27-checkpoint evaluation uses50 environments,500 steps,seed100000,
  saved EMA/normalizer and100 diffusion inference steps. SR is exclusively
  `test/mean_score`, checked against all50 binary per-environment maxima.
  Preflights are excluded. No training or remote deletion.
- Initial scheduler used idle RTX3090 GPUs3/4/6. On the user's GPU-utilization
  follow-up, rechecked the October10 log explicitly authorizing shared GPU5.
  GPU5 retains its pre-existing9339MiB allocation; its owner is not visible
  in this container. Preserve it and move pending Bulb evaluations to GPU5.
  Stop only owned GPU6 queue PID1724378, not its running Gear epoch200
  evaluator PID1734115; a replacement queue waits for that evaluator to
  exit and then resumes Gear only. This prevents duplicate Bulb launches.
- Fifteen one-second samples showed GPU3/4/6 utilization fluctuating between
  0 and92%, while rollout logs advanced. Low instantaneous utilization alone
  does not establish a stalled evaluation; checkpoint loading, simulation
  and policy inference alternate. No throughput protocol change or extra
  occupancy workload was introduced.
- Persistent automation and raw results:
  `/data/wangzihao/outputs/manifeel/eval/hypernet_Resnet_fusion_batch8_n50_steps500_seed100000_20261011/`.
  Materialization audit and upload logs use sibling `checkpoint_collections/`
  and `upload_logs/` directories. Final upload/result verification is pending.
- User changed the remote destination to the repository-root folder
  `hypernet_Resnet_fusion/`, without `checkpoints/`. Stopped only the obsolete
  upload process and report waiter; GPU evaluations remain running. Reuse
  the27 existing ModelScope LFS blobs by their already-verified source SHA-256
  after rechecking the original pinned remote manifests, creating only
  new root-prefix paths. The SDK's LFS batch endpoint returned empty lists;
  do not treat that as positive existence evidence. The existing source
  repository entries provide the verified blob identities instead.
  Keep every old remote path. Updated report publication/verification to
  the new root prefix; the local checkpoint/report paths remain unchanged.
- Root-folder publication completed and verified:27 checkpoint paths,
  sizes and SHA-256 match the materialized files; all four metadata files
  also match. Before/after full-repository manifests confirm every existing
  path outside the new prefix remains present with its original checksum.
  No remote deletion or redundant checkpoint-byte upload was performed.
  Evidence: `upload_logs/hypernet_Resnet_fusion_batch8_20261011/root_upload_verified.json`.
- Completed all27 formal evaluations, validating50 binary reward maxima
  per run and auditing runtime cameras, EMA, fusion flags, batch8 and100
  diffusion steps. Epoch100/200/300 nine-task macro SR:
  62.00%/64.22%/58.67%; all27 mean61.6296%,832 successes/1350 rollouts.
  All nine task preflights plus the additional GPU5 shared-resource preflight
  are excluded. The scores reuse the same evaluation seed across epochs.
- Generated `checkpoints/hypernet_Resnet_fusion_Results.md` and collection
  `Results.md`, CSV/JSON; published reports under remote root
  `hypernet_Resnet_fusion/` and verified all report and checkpoint hashes.
  Paper reference is arXiv2505.18472v2, TableII Vision+TacRGB and TableVI;
  explicitly retain the three-seed/last10-epoch and Nut/Bulb protocol caveats.
- Two operational pitfalls: changing a running Bash launcher's bytes caused
  the original GPU3/GPU4 wrappers to report parse errors after their assigned
  evaluator outputs were already complete; all27 JSONs were subsequently
  validated independently. Use versioned new launchers instead of live edits.
  ModelScope CLI normalized CSV CRLF to LF; generate results CSV with explicit
  LF line endings so local and remote byte sizes/checksums match exactly.
- Fixed task-to-GPU queues leftGPU6 idle after11:34UTC andGPU3 after11:50UTC;
  use checkpoint-level work queues for future multi-epoch evaluations.
  No additional training or occupancy workload was launched to mask idle GPUs.
- Final independent local/result audit passed; all27 raw scores, protected
  inventory, both Markdown copies,27 published checkpoint identities and
  seven metadata/report hashes agree. Focused vision-key tests8 passed;
  shell syntax and `git diff --check` passed. All owned evaluation processes
  ended; GPUs3/4/6 were released and GPU5's old allocation was retained.
- The final full-remote-tree snapshot no longer contained the obsolete
  `checkpoints/hypernet_Resnet_fusion/` prefix, although it was present and
  checksum-identical immediately after root publication. This run issued
  no delete/sync operations; the cause of that intervening remote change
  is unconfirmed. Do not restore or modify unrelated remote paths.
  Final requested paper numbers supplied directly by the user agree with
  every paper comparison cell; no additional web search is needed.
- Added a signed comparison row beneath each task and the macro-average row:
  SR minus the user-supplied paper mean, in percentage points. CSV/JSON
  preserve per-epoch and averaged differences. All27 average difference
  is+5.1852pp; Ball Sorting's three-epoch mean is−12.00pp. Validated all
  signs, units and mean identities against unchanged raw evaluation scores,
  then republished/verified only reports and metadata, without reevaluation,
  checkpoint transfer or remote deletion.
- Rechecked the live ModelScope `master` recursive file API before proposed
  cleanup: root `hypernet_Resnet_fusion/` contains9 directories and31 files
  (27 LFS checkpoints plus4 metadata files). All files have regular-file
  mode33188 (`100644`); no symlink mode40960 (`120000`) entries. Every
  checkpoint size/SHA-256 still matches the publication audit. Local
  `checkpoints/hypernet_Resnet_fusion/` likewise has31 files and zero symlinks.
  Saved live response beside the upload audit as
  `remote_file_type_check_20261011.json`. No remote/local deletion performed.
- Cleanup inventory from the live recursive `master` API saved as
  `remote_cleanup_inventory_20261011.json` beside the upload audit:
  `1011_3correctedTask/` has9 checkpoints, all SHA-256-identical to the
  retained root collection, plus an old README. `0929ours/` has15 identical
  retained checkpoints and12 nonduplicate checkpoints (the three superseded
  task series and3 `fusionhyper` epochs). `checkpoints/` has9 identical
  checkpoints under its obsolete collection prefix,4 old metadata files,
  and9 nonduplicate root-level multi-task FM epochs100 through900. Therefore
  whole-directory deletion is not exclusively duplicate cleanup; archive or
  explicitly discard the nonduplicate series first. No deletion performed.
- User requested the final layout: removed all separate comparison rows and
  placed only Avg SR Δ in the large table's last column, in signed percentage
  points. Updated both Markdown copies and the report generator, republished
  reports to the same ModelScope root folder, and verified the8-column,
  nine-task plus macro-average layout. Evaluation scores remain unchanged.
