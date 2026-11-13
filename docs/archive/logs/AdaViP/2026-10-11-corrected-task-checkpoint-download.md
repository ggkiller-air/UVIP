# Corrected three-task checkpoint download (2026-10-11)

- Downloaded `ggkiller/multi-fm` revision
  `4e8380b8a329d8e36eaef1e5509d728dee59a9df`, subtree
  `1011_3correctedTask/`, with all HTTP/SOCKS proxy variables unset:
  `modelscope download --repo-type model --revision 4e8380b8a329d8e36eaef1e5509d728dee59a9df --local-dir /data/wangzihao/checkpoints/modelscope/multi-fm --max-workers 3 --include '1011_3correctedTask/*' -- ggkiller/multi-fm`.
- Files persist under
  `/data/wangzihao/checkpoints/modelscope/multi-fm/1011_3correctedTask/`;
  `checkpoints/1011_3correctedTask` is a symlink to that directory.
  Tasks: `ball_sorting`, `object_search`, `peg_reorientation`; each has
  `latest_epoch100.ckpt`, `latest_epoch200.ckpt`, `latest_epoch300.ckpt`.
  Also retained the upstream README. No existing checkpoint was replaced.
- All ten files match the remote manifest's byte sizes and SHA-256 values:
  47,677,003,095 bytes total; nine checkpoints and one README, no remaining
  `.incomplete` files. No checkpoint deserialization, GPU work, or training.
- Remote manifest, download log, and verification log are under
  `/data/wangzihao/outputs/manifeel/download_logs/` with prefix
  `multi-fm_1011_3correctedTask_` and suffixes `manifest.json`,
  `download.log`, and `verification.log`.
