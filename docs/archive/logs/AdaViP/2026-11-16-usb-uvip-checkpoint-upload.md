# USB UVIP A-F selected checkpoint upload

- User authorized uploading all12USB UVIP runs at E20/E60/E100/E200 to
  `ggkiller/UVIP/Single-Task/usb_insertion`, direct without proxies, Git
  transport, or an additional hash pass.
- Verified all12formal Slurm jobs514160/514162--514172 completed with exit0:0;
  all12`COMPLETE.json` records report E200/global_step127600. Each run retains
  E20/40/.../200 and latest, with10external fixed-snapshot copies.
- Release prefix: `Single-Task/usb_insertion/uvip_ablation_20261116/`;
  checkpoint layout `<A-F>/teacher<05|20>/epoch<20|60|100|200>.ckpt`.
  Exactly48original full-workspace checkpoints,214176949808bytes, plus
  README.md and checkpoints.json describing variants, initialization,
  utility supervision, training schedule, paths and byte sizes.
- B/D/E have no utility-label supervision but retain separate teacher05/20
  EMA ResNet initializations. A/C/F include one utility-only warmup epoch.
- Persistent upload directory:
  `/data/wangzihao/outputs/modelscope_uploads/UVIP_USB_ABCDEF_E20_E60_E100_E200_20261116/`.
  Uses hardlink staging, a process lock, authenticated ModelScope HTTPS SDK,
  8workers,10files per commit, resumable SDK cache, and bounded retries.
  All proxy environment variables removed. No remote synchronization/deletion.
  Only SDK-required digest handling; no independent hashing or payload reread
  for verification. Final checks compare remote paths and byte sizes.
- Started2026-11-16 16:53CST. Completion is recorded in SUCCESS.json after
  checking all50remote files and preserving existing repository path sizes.
- Completed2026-11-16 17:55:10CST:48checkpoint PUT uploads and50files committed,
  zero failures/deletions. All12groups contain exactly E20/E60/E100/E200;
  remote path/size verification passed for all50files. Total including
  metadata214176958080bytes. Existing path-size changes:0. Receipt:
  `SUCCESS.json` in the persistent upload directory above.
