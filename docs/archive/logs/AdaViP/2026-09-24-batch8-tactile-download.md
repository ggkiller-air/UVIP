# Batch-8 tactile checkpoint download (2026-09-24)

- Downloaded `ggkiller/multi-fm@master` subtree `batch8_tactile/**` directly
  with all HTTP/SOCKS proxy variables unset using `modelscope download`,
  `--local-dir checkpoints`, and `--max-workers 3`.
- Stored six checkpoints under `checkpoints/batch8_tactile/{baseline,Film_Fusion}`:
  epochs 100, 200, and 300 per variant. Total size: 33,759,478,443 bytes.
- Verified all six files against the ModelScope API SHA-256 values; no
  `.incomplete` files remain. Download log:
  `/data/wangzihao/outputs/manifeel/download_logs/multi-fm_batch8_tactile.log`.
- Saved configs identify both variants as Power Plug Insertion checkpoints
  (`isaacgym_config_power_plug.yaml`); the baseline uses TacRGB, while FiLM
  Fusion uses the paired tactile observation key. Pulled `origin/main` at
  `81f467b` before evaluation, preserving local modifications.

## Power Plug baseline evaluation

- Ran an epoch-100 preflight on GPU 1 (`n_test=1`, `max_steps=8`) successfully.
- Ran epochs 100, 200, and 300 with physical RTX 3090 GPUs 1, 2, and 3,
  respectively. Each used `n_test=10`, `n_test_vis=0`, `max_steps=500`, and
  `test_start_seed=100000`; each wrote `eval_log.json` with 10 per-env success
  values. All three GPUs returned to 2 MiB and 0% utilization afterward.
- The original final-info-window `test/success_rate` reported epoch 100 =
  3/10 (0.30), 200 = 6/10 (0.60), and 300 = 3/10 (0.30); its aggregate was
  12/30 (0.40). These **are not full-rollout benchmark results**: the
  reset-derived benchmark `test/mean_score` was 0.60, 0.70, 0.50. For the
  metric distinction see `docs/manifeel_benchmark_results.md`.
- Results and individual process logs:
  `/data/wangzihao/outputs/manifeel/eval/batch8_tactile_baseline_power_plug_n10_steps500_seed100000/epoch{100,200,300}`.
- FiLM Fusion epoch-100 preflight stopped before simulation because the saved
  config references a missing pretrained CLIP RN50 checkpoint at
  `/public/home/wangzihao/projects/Piper_adavip/checkpoints/pretrained/clip/RN50.pt`.
  The Sparsh checkpoint and both upstream source roots are also absent at their
  configured paths. Per user request, no formal FiLM evaluation was launched.

## FiLM asset repair

- The ModelScope CLI preserved repository-relative paths below each
  `--local-dir`, but the asset downloader checked for flat filenames. Fixed
  `scripts/manifeel/download_power_plug_adavip_film_fusion_assets.sh` to use
  one asset root and match the actual download layout; reruns skip existing
  nonempty files. Re-running the script completed without another download.
- Verified ModelScope SHA-256 for the downloaded CLIP RN50 (255,827,503 bytes),
  Sparsh ViT-B (1,777,689,733 bytes), and both source archives; moved all four
  files from the checkout into
  `/data/wangzihao/checkpoints/manifeel/film_fusion/pretrained/film_fusion/`.
  Unpacked sources are under the same asset root's `source/` directory.
- The four `ADAVIP_FILM_FUSION_*` paths printed by the downloader resolve in
  the current YAML; with those paths set, both frozen encoders initialized on
  CPU (feature widths 1024 and 768). The three saved FiLM checkpoints embed
  literal original absolute paths rather than these environment interpolations,
  so evaluation must override their saved paths or provide compatibility
  symlinks before launching. No FiLM GPU evaluation has been launched.

## FiLM evaluation preparation

- Moved unpacked CLIP and Sparsh inference sources to `third_party/CLIP` and
  `third_party/sparsh`; removed empty top-level `clip`, `sparsh`, and
  `source_archives` directories. The downloader now unpacks to `third_party`
  while keeping model weights and source archives under `/data/wangzihao/`.
- Searched repository `.gz` files. Kept CLIP's gzip vocabulary (referenced by
  its tokenizer) and the licensed Isaac Gym `.tar.gz` archive (referenced by
  `common.sh` and environment setup). No unreferenced gzip files remained in
  the repository.
- Added single-task checkpoint config remapping for both pretrained backbones,
  with explicit physical-GPU dispatch that preserves FiLM's tactile-pair
  rollout implementation. Baseline runner selection remains unchanged.
- CPU-only validation: 12 tests passed, one dataset-dependent training
  dry-run deselected. Loaded the actual FiLM epoch-100 checkpoint with meta
  tensors; its saved paths resolved to the local weights and `third_party`
  sources. No GPU-dependent evaluation was launched pending confirmation.

## FiLM Fusion Power Plug evaluation

- After GPU confirmation, the epoch-100 one-environment/eight-step preflight
  and ten-environment/eight-step capacity preflight both passed on physical
  GPU 1. The formal runs used physical RTX 3090 GPUs 1, 2, and 3 for epochs
  100, 200, and 300, respectively; policy, PhysX, and graphics used each
  process's selected physical GPU ordinal. Observed device use was about
  5.8 GiB during the parallel rollouts; each GPU returned to 2 MiB and 0%
  utilization afterward.
- Each formal run completed `n_test=10`, `n_test_vis=0`, `max_steps=500`,
  `test_start_seed=100000` without a traceback. The simulator-info-derived
  final-info-window `test/success_rate` values were epoch 100 = 0/10 (0.00),
  epoch 200 = 1/10 (0.10), and epoch 300 = 1/10 (0.10); aggregate = 2/30
  (0.066667). The
  reset-derived **benchmark success rates** `test/mean_score` were 0.10,
  0.20, 0.10. Do not substitute the final-window diagnostic values.
- Result JSONs and separate process logs are under
  `/data/wangzihao/outputs/manifeel/eval/batch8_tactile_film_fusion_power_plug_n10_steps500_seed100000`.
