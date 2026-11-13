# Stage 2 T2 checkpoint download

- Downloaded `ggkiller/Manifeel-ckpts1018` directory
  `stage2_t2_jobs387293_387295_20261026` at revision
  `245855526feeae1eeea4e6d50e3e1207273af009` into
  `/root/Project/UVIP/code/AdaViP/checkpoints/`, preserving the remote directory tree.
- Used direct HTTPS with proxy environment variables removed and
  `curl --noproxy '*'`; no proxy was used.
- All 10 full workspace checkpoints (MLP and Transformer, epochs 20, 50, 100,
  200, 300) and `manifest.json` passed byte-size and SHA256 verification.
  Total: 50,249,402,258 bytes (46.80 GiB). Confirmed all 11 final files exist
  at their expected sizes and the download process has exited.
- Download log, pinned remote file metadata and verification report:
  `/data/wangzihao/outputs/manifeel/download_stage2_t2_20261026/`.
