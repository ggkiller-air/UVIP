# UVIP workspace migration

- Moved the working repositories and root reports into `/root/Project/UVIP`; `/root/Project` now contains only `UVIP` and the untouched `Schema_Flex` project. Shared source remains `code/AdaViP` with the `adavip` package name unchanged.
- Preserved original Git histories in `.git-history` and local changes in the new unified source snapshot. Runtime dependencies remain independent and pinned in the root `dependencies/lock.json`; local dependency patches are retained there.
- Rebound 152 dependency/runtime symlinks and 130 environment metadata/launcher files. Existing environments were reused, with backups under `UVIP/.local`. Original root compatibility aliases were removed after relocation.
- Running ManiFeel ablation uses its existing output-directory source snapshot; all 179 receipt hashes remain unchanged and dependencies resolve through the relocated third_party. No experiment was stopped or restarted.
- Workspace checks find all six required source entries and ten dependency/asset directories. Environment checks locate IsaacGym, TacEx, IsaacLab and adavip under the new paths. H200 must retain its own uncommitted training changes and active job paths when merging this evaluation-machine snapshot.
- Additionally rebound 10 local runtime launchers/helpers and the Vulkan ICD configuration; its library path resolves under the new workspace.
- Completed AdaViP pytest run using the existing ManiFeel launcher environment and two CPU threads: 439 passed, 3 skipped, 3 failed due to absent pih_quan_June06 / sorting_quan_Aug8 training datasets. No model changes or data downloads were made to mask those failures.
- Consolidated owned documentation into four daily entrypoints, with original reports/logs preserved under docs/archive and technical references under docs/reference. Internal compatibility links preserve code-local docs paths.
