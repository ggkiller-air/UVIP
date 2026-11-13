# H200 unified workspace synchronization

- Fetched UVIP main at `32f9d28c966078ef5a4cb4b50d4cd322cd72b385`; merged AdaViP residual HEAD `7feb1cb453e92c637e7597886039d8a7f447f2b3` plus all dirty-main changes, and UniVTAC `2335d59c00571fff032cc7ea0a19703ec147061a`, against their recorded import bases.
- Preserved evaluator loader changes and equivalent timestep-device fix. Added process-local H200 environment launchers; kept shared editable installs and active immutable snapshots unchanged.
- AdaViP CPU suite:489passed,6skipped. UniVTAC Stage2 CPU preflight and exact continuation pass; timestep tests3passed,3skipped. No GPU simulation or new training submitted.
- Old source inventory10,356files unchanged; running ManiFeel source manifests454+306entries pass. Data, weights, original Git bundles and detailed verification logs remain local.
- Complete source/directory/environment audit and deferred cleanup conditions: [H200 sync record](../../operations/h200_source_merge_20261113.md). Main result snapshots remain unchanged.

- Follow-up: user explicitly authorized checkpointed interruption/requeue and requested only UVIP at the projects root. Saved B32/B64/B128/B256 updates562865/337539/332521/146243, hardlinked full checkpoints outside active runs, and held all eight original trainer/publisher jobs during relocation.
- Moved old Git worktrees into UVIP/.local/legacy-worktrees, placed third_party/assets physically under maintained roots, repaired snapshot dependency links and five editable metadata files, and repaired AdaViP worktree pointers. Uni-VLaT retained as a separate local repository at integrations/Uni-VLaT; only its environment default root changed. Original trainer source manifests454+306entries remain exact.
- Released all original job IDs with UVIP WorkDir; no training parameters or output paths changed. Current state and preserved checkpoints: [workspace](../../../operations/workspace.md).
- Consolidated17scattered project documents, archived the superseded sync request and migration reports, and added current workspace/reference/archive navigation. Requirements, licenses, upstream package manuals and experiment evidence retained; relocated Markdown links checked against original targets.
