# User cache and editor cleanup (2026-10-31)

- User authorized cleanup after the storage audit. Removed only pip download
  cache `/root/.cache/pip` (17.419 GiB), npm cache `/root/.npm/_cacache`
  (3.682 GiB), eight unused VS Code server versions (5.143 GiB), and four
  unused Cursor server versions (1.749 GiB): 30056992768 allocated bytes,
  27.993 GiB total. Project artifacts, checkpoints, model/data caches,
  Conda environments, editor settings/extensions, and `.codex` were preserved.
- Rechecked process executable/cwd/cmdline/maps/open-file references before
  deletion; checked allowed paths, directory inode/device, and symlink/mount
  status. Retained newest installed versions: active VS Code
  `Stable-2c33b50b16c472efe58357d1d2a8a5414bc23fbf` and Cursor
  `4f02290ccd9304f0e6bf8ee85f6e9106f02ac1f0`.
- Completed at 04:34:56 UTC without errors. Verified all 14 target directories
  absent, retained versions present, and active VS Code processes surviving.
  Filesystem available space increased from 140.722 to 168.730 GiB during
  deletion; shared-disk activity can affect the measured difference.
- Reproducible script and exact inventories/results/verification:
  `/data/wangzihao/outputs/storage_cleanup_20261031/` (`cleanup.py`,
  `plan.json`, `result.json`, `verification.json`). No GPU work or code tests.
