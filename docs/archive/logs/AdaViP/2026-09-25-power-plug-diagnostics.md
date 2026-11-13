# Power Plug batch-8 diagnostic evaluation (2026-09-25)

- Before GPU work, RTX 3090 GPUs 1, 2, 3, 4, and 6 showed 2 MiB/0% each;
  GPUs 0, 5, and 7 had existing jobs and were not used. The user explicitly
  authorized use of all idle GPUs without renewed confirmation.
- At the start of diagnosis, the configured Power Plug Zarr store was missing.
  It was later downloaded and extracted; the dataset audit and matched
  warm-start ablations below replace that earlier limitation.

## Info-window diagnostic correction

- The upstream `MultiStepWrapper` retained `info` in a deque of at most
  `n_obs_steps + 1` entries. Thus the earlier baseline `test/success_rate` only
  checked the final 3 steps; FiLM only checked the final 8. These are not
  full-episode info-derived diagnostic rates. The local `FullInfoMultiStepWrapper`
  retains all simulator info entries for both device-aware runners without
  editing the pinned upstream dependency. This does **not** invalidate the
  upstream benchmark `test/mean_score` under the 500-step task protocol; see
  `docs/manifeel_benchmark_results.md`. A unit test covers a transient early
  success.
- The corrected 10-environment, 500-step, seed-100000 episode-ever successes
  at epochs 100/200/300 are **baseline 6/10, 7/10, 5/10** and **FiLM
  1/10, 2/10, 1/10**. These replace prior last-window numbers (baseline
  3/10, 6/10, 3/10; FiLM 0/10, 1/10, 1/10). Epochs reuse the same seeds, so
  totals 18/30 and 4/30 are descriptive, not 30 independent trials.
- The old and corrected epoch-200 baseline runs produced identical executed
  action means and both report 7/10 when evaluated over all 500 steps. The
  corrected runner's `test/success_rate` matches the independent per-step
  diagnostic trace for all six checkpoints.

## Inputs and failure stage

- Checkpoint-embedded action and state normalizers agree between baseline and
  FiLM (checked for epoch 200). For all paired corrected runs, the maximum
  initial end-effector and socket position differences are zero. Raw wrist and
  tactile inputs are within [0, 1]; no obvious 255x image scaling error.
- FiLM uses a current/previous-five-frame tactile pair. Its first pair is
  identical due to initial padding; mean absolute current-vs-past differences
  over the rollouts are 0.00078, 0.00083, and 0.00066 at epochs 100/200/300.
  The initial lack of Zarr prevented an input-distribution audit; the completed
  audit is recorded below.
- As an approach-only proxy, the number of environments whose plug center
  came within 10 mm of the socket center was 7/8/5 for baseline and 2/2/1
  for FiLM at epochs 100/200/300. The task's actual success criterion is
  keypoint-based; center distance must not be substituted for success.
  FiLM's final plug/socket center separations are often about 3–5 cm.
- Mean absolute **executed** z-action values are 0.280/0.254/0.385 for baseline
  versus 0.437/0.452/0.461 for FiLM. Both models emit finite actions. The
  data localize the failure to approach/alignment but do not establish whether
  perception, learned action bias, contact dynamics, or their interaction is
  the causal explanation.

## Controlled inference interventions

- Same epoch-200 FiLM checkpoint, same 10 initial states and seed: original
  2/10; bypass residual FiLM 0/10; bypass cross-attention 1/10; zero Sparsh
  features 2/10. These are **inference-only sensitivity checks**, not models
  retrained with components removed. The ablated inputs are out of training
  distribution and cannot establish the benefit of a module in isolation.
  All three interventions were rerun with the corrected runner and wrote
  complete `eval_log.json` files with independent trace/runner SR agreement.
- The state normalizer's quaternion-first-component training range is
  [0.9962437, 0.9999984] with scale 532.66. Three FiLM trajectories (one
  epoch-200 environment, two epoch-300 environments) have instantaneous
  quaternion sign changes with adjacent dot products about -1, despite nearly
  identical physical orientations. Their normalized state norm can exceed
  1000; no baseline trajectory had this flip. This is a reproducible
  observation/normalization failure, but most FiLM failures occur without it.
- Canonicalizing quaternion sign only at policy inference corrected 3
  observation pairs at epoch 200 and 56 at epoch 300; the final conditioning
  norm dropped from 117.47 to 13.73 and from 218.44 to 14.89. Episode
  successes remained 2/10 and 1/10 with the same per-environment outcomes.
  The correction prevents a numerical outlier but does not explain the main
  baseline-to-FiLM performance gap.

## Artifacts and verification

- All rollout traces, per-env successes, predicted and executed action arrays,
  images, activation summaries, and two epoch-200 videos per method/ablation
  are under `/data/wangzihao/outputs/manifeel/eval/diagnostics_batch8_power_plug_20260925`.
  OpenCV verified the baseline and FiLM epoch-200 recordings each contain
  500 frames at 10 FPS. The first set of exploratory `*_none_*` and
  `Film_Fusion_no_attention_*` runs completed 500 simulator steps but raised
  a success-rate-disagreement guard before writing final JSON; their intact
  traces exposed the truncated-info bug. Use `corrected_*` directories for
  clean, fully completed evaluation artifacts.
  Rebuild `diagnostic_summary.json` with
  `python scripts/manifeel/summarize_power_plug_diagnostics.py --root /data/wangzihao/outputs/manifeel/eval/diagnostics_batch8_power_plug_20260925`.
- CPU tests passed (60 passed, one skipped, two missing-dataset launcher
  tests deselected). No simulator, pretrained sources, training data, or
  checkpoint files were modified.

## Dataset restoration and controlled training (2026-09-25)

- Downloaded the official `plug_quan_Aug02.zip` (3,794,136,821 bytes) using
  `MANIFEEL_UNSET_PROXY=1 MANIFEEL_HF_ENDPOINT=https://hf-mirror.com`
  and extracted its 11,065 entries to
  `/data/wangzihao/datasets/manifeel/plug_quan_Aug02` with Python `zipfile`
  because the host lacks `unzip`. The archive has no absolute or `..` paths;
  archive and dataset remain outside Git. Added a Python fallback to the
  downloader for reproducibility on this host.
- `audit_power_plug_inputs.py` loaded the actual 50-episode Zarr store and
  sampled 32 of 4,932 training sequences. Training and rollout mean wrist
  values were 0.6882 and 0.7244, and paired tactile values were 0.4715 and
  0.4694; both use identity image normalization. Paired-frame mean absolute
  differences were 0.00180 (sampled training) and 0.00083 (rollout); the
  distributions overlap, but the sample and rollout statistics are not matched
  by time/state. PNGs and `input_audit.json` are under the evaluation root's
  `dataset_audit/` directory. Side-by-side first training/eval image captures
  show matching wrist and tactile scene layout; no obvious modality swap.
- Added train-time `concat`, `film`, and `film_attention` modes retaining the
  same frozen CLIP RN50 and six-channel Sparsh weights, DP shape, dataset,
  batch size 8, and seed 42. A short preflight verified batch-8 training,
  loader and val behavior, ~8.5 GiB GPU memory, and checkpoint output.
  Another preflight loaded the same epoch-200 FiLM Fusion checkpoint with a
  fresh optimizer and verified training. The three modes are **warm-start
  fine-tunes**, not independent scratch retrainings; the starting checkpoint
  was previously trained with FiLM and attention. These outcomes cannot alone
  establish the effect of architecture selection from scratch.
- Full test suite after dataset extraction: 67 passed, one skipped.
- CPU thread oversubscription slowed two simultaneous warm-start launches;
  their first attempts were intentionally terminated (exit 143) after about
  100 of 617 steps in epoch 0. Restarted from the same epoch-200 checkpoint
  and seed with `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`;
  use only the `_threads4` directories for their completed runs. The
  `film_attention` control continued uninterrupted on GPU 3.
- Started matched **scratch** `concat`/`film`/`film_attention` batch-8,
  seed-42, 400-epoch runs on free RTX 3090 GPUs 1/2/4, respectively, with
  unchanged dataset, model widths, LR and cosine scheduler, 50-epoch
  checkpoint cadence, 10-epoch validation cadence and offline logging.
  Disabled the optional extra best-validation checkpoint to conserve disk;
  periodic and final checkpoints remain enabled. Process IDs and exit codes
  are recorded under
  `/data/wangzihao/outputs/manifeel/diagnostic_ablations_batch8_20260925/`.
  Before launch these GPUs each showed 4 MiB and 0% utilization; GPUs 0/5/7
  retained other users' jobs; 476 GiB disk and 200 GiB available RAM remained.
- The three **warm-start** controls each completed 2 full epochs (617 updates
  per epoch), full 18-batch validation, and matched 10-environment, 500-step
  seed-100000 evaluations with 500-frame video recordings. Final validation
  losses: concat 0.19589, FiLM 0.21475, FiLM+attention 0.23407. Full-episode
  successes: **1/10, 2/10, 1/10** respectively; original FiLM epoch-200
  checkpoint was 2/10 and upstream baseline epoch-200 was 7/10. All initial
  simulator states match exactly; all actions/features are finite. Only 1/2/1
  environments came within 10 mm of socket center, respectively. Lower
  imitation validation loss did **not** correspond to improved simulator
  success here. This short FiLM-trained warm-start does not substitute for
  complete architecture-matched scratch training. Per-environment trajectories,
  images and videos are under
  `/data/wangzihao/outputs/manifeel/eval/diagnostic_ablations_batch8_20260925/`.
- Started `scripts/manifeel/evaluate_power_plug_scratch_ablations.sh` as a
  detached monitor. It waits until the epoch-100/200/300/400 checkpoints
  are fully written, checks GPUs 3/6 are idle before each new simulator job,
  evaluates each of the three modes on the same 10 seeds for 500 steps with
  diagnostics and a video, and writes the per-run summary. Monitor PID/log
  and results live under
  `/data/wangzihao/outputs/manifeel/eval/diagnostic_scratch_ablations_batch8_20260925/`.

## Evaluation-host boundary correction (2026-09-25 10:05 UTC)

- The user clarified that **this server is evaluation-only** and all training
  belongs on a separate training server. I had incorrectly run short warm-start
  training and launched three 400-epoch scratch runs here. Immediately stopped
  all three scratch process groups and the automated-evaluation monitor;
  verified GPUs 1, 2, 3, 4, and 6 returned to 2 MiB and 0% utilization, with
  no remaining training or watcher processes. Scratch runs had reached only
  epoch 8 of 400; they are **not** completed experiments or valid ablation
  comparisons. Their partial checkpoint files and all locally generated
  warm-start checkpoints were removed; original six ModelScope checkpoints
  remain untouched. The temporary watcher script and warm-start training hook
  were removed from the repository. Existing evaluation JSON, traces, videos,
  input audit, and experiment logs remain for transparency. Do not restart
  any training job on this host.
- For the evaluation-only conclusion, use the corrected full-episode baseline
  versus FiLM Fusion results and the inference-only sensitivity checks above.
  The warm-start numbers are exploratory and should not be reported as a
  proper train-time ablation. No scratch-training causal verdict is available.
- Post-cleanup validation: 66 tests passed and one skipped; `git diff --check`
  passed. The three incomplete scratch checkpoints and three completed
  warm-start checkpoints generated on this host were removed, recovering
  roughly 34 GiB; only the six original downloaded checkpoints, evaluation
  artifacts and lightweight training logs were retained. At 10:05 UTC,
  no training or watcher processes remained; GPUs 1/2/3/4/6 were idle.
- The evaluation host has no configured SSH training-host alias and no
  `sbatch` executable. Training-server hostname/account and artifact paths
  were not provided, so no training-server jobs were started. Any future
  scratch ablation must run there, never on this host.

## Curated success and failure videos

- On evaluation-only RTX 3090 GPUs 1 and 2, reran the original baseline and
  FiLM Fusion epoch-200 checkpoints with `n_test=10`, `n_test_vis=10`,
  `max_steps=500`, and `test_start_seed=100000`. The full-episode success
  rates remained 7/10 and 2/10, respectively. Both runs completed normally;
  video keys match physical environment indices.
- Saved eight selected full-length videos under
  `/data/wangzihao/outputs/manifeel/eval/selected_success_failure_videos_20260925/highlights`:
  baseline successes 0/2, failures 1/5; FiLM successes 0/6, failures 2/3.
  The manifest records each simulator-derived episode success label, first
  success step, input checkpoint and original eval log. Independently decoded
  all eight videos: each has 500 frames, 10 FPS, and 768×256 resolution.
  No training was started; GPUs 1/2 returned to 2 MiB and 0% utilization.

## AdaViP FiLM Fusion epoch-200 50-environment evaluation

- Evaluated the original `checkpoints/batch8_tactile/Film_Fusion/latest_epoch200.ckpt` on physical RTX 3090 GPU 4, leaving occupied GPUs 0/5/7 untouched. A separate `n_test=50`, 8-step capacity preflight completed before the formal run; observed GPU usage during the formal run was approximately 10.4 GiB.
- Ran `scripts/manifeel/eval_single_task_checkpoint.py` with `--n-test 50 --n-test-vis 0 --max-steps 500 --test-start-seed 100000 --device cuda:4 --diagnostic`. No training or inference ablation was performed.
- All 500 simulator steps completed, with 4/50 full-episode successes (0.08) in physical environment indices 19, 20, 23 and 30. The full-info `test/success_rate` agreed with the independently recorded per-step success trace; benchmark `test/mean_score` was also 0.08. No nonfinite predicted actions were recorded. Isaac Gym emitted an FBX-import warning without interrupting evaluation.
- Evaluation JSON, full rollout/action traces, feature statistics, input samples and process logs are under `/data/wangzihao/outputs/manifeel/eval/batch8_tactile_Film_Fusion_adavip_epoch200_power_plug_n50_steps500_seed100000_20260925/`. GPU 4 returned to 2 MiB and 0% utilization afterward.
