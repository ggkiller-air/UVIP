# USB E10–E100 checkpoint upload

- User explicitly authorized uploading the completed four single-task dense
  checkpoint series to `ggkiller/UVIP`, under `Single-Task/usb_insertion`,
  using direct transport without proxies or additional hash checks.
- Upload exactly40fixed checkpoints: paper/all × dropout0%/5% × E10/20/.../100.
  Total262616393840bytes. All runs completed E100/68700updates using the
  original1000-epoch learning-rate schedule. No rolling latest or other
  training series is included.
- The four existing `paper_drop00`, `paper_drop05`, `all_drop00`, `all_drop05`
  directories already contain older E100 checkpoints. Place the complete new
  series in each directory's `ep1000_stop100_ckpt10/` child, preserving both
  runs' identities and the old files.
- Source:
  `/data/wangzihao/experiments/manifeel/usb_native_dp_dense10_stop100_20261115_002725/runs/`.
  Upload manifest, hard-link staging, process lock, progress and receipts:
  `/data/wangzihao/outputs/modelscope_uploads/UVIP_USB_dense_E10_E100_20261115/`.
- Reuse the authenticated ModelScope HTTPS SDK with all proxy environment
  variables removed,8parallel workers,10files per commit and resumable SDK
  cache. No Git transport or remote synchronization/deletion. Local checks
  use stat/inode metadata; final verification uses remote paths/byte sizes.
  Only the SDK's required upload digest handling reads payloads for hashes;
  no independent checksum pass is performed.
- Started11:21:37CST. Final status is recorded in the upload directory's
  `SUCCESS.json` only after all40remote paths match the manifest sizes.
