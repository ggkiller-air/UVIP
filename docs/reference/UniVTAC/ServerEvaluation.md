# Evaluation on this server

This checkout uses Isaac Sim **4.5.0**, Isaac Lab **2.1.1**, Python **3.10**,
PyTorch **2.5.1+cu124**, and the bundled, modified TacEx source. Do not switch to
`isaac51` with these checkpoints: the published checkpoint release targets 4.5.

## Headless tactile binding correction (October 14, 2026)

Earlier completed headless rollouts, including the six-task `0/10` screening,
ran with PhysX scene queries disabled. The tactile gelpads had no attachment
points and emitted empty-point SVD/NaN warnings. These recorded failures do not
measure policy quality with correctly bound tactile sensors.

`BaseTaskCfg.sim` now explicitly enables scene queries, which TacEx needs to
compute gelpad attachments. Tactile setup rejects fewer than three attachment
points instead of silently continuing. A same-seed headless comparison changes
both gelpads from zero to 83 attachment points and eliminates the empty-point
calibration warnings. See `docs/HyperNetEvaluationDiagnosis.md` for evidence,
diagnostic limitations, and follow-up results. Do not reuse the earlier scores
as a benchmark of the corrected environment.

### Per-episode ACT debug recording

Append `--debug_record --debug_snapshot_every 25` to the evaluation command to
record a fixed-policy rollout without changing image preprocessing, temporal
aggregation, action targets, or the number of simulation steps per action:

```bash
ACT_RUN_DIR="$PWD/checkpoints/1013ACTHyperNet/lift_can" \
UNIVTAC_SIM_THREADS=8 UNIVTAC_NUM_THREADS=1 \
bash scripts/server_eval.sh 6 lift_can demo ACT/deploy \
  --total_num 10 --start_seed 1000000 --max_seed 1000099 \
  --debug_record --debug_snapshot_every 25
```

Only use an available GPU; this command does not reserve GPUs owned by other
users. Ten episodes use distinct seeds and reset the same single environment
sequentially. Object selection/pose and grasp perturbations depend on the task;
this is not ten different task definitions. Initialization errors are excluded
and replaced with later seeds within the bounded range.

Artifacts are under `eval_result/ACT/lift_can/deploy/<timestamp>/debug/`:

- `results.md` and `summary.json`: live completed/success counts, attachment
  counts, checkpoint hashes, configuration, excluded errors, and per-seed results.
- `seed-<seed>/steps.jsonl`: flushed after each policy step, with observed and
  normalized joints, executed actions, tracking error, tactile depth, object and
  end-effector poses, and can orientation/in-hand displacement metrics.
- `seed-<seed>/trajectory.npz`: normalized full action chunks and their query
  times, executed actions, observed joints, and normalization statistics.
- Initial, every-25-action, and final observation `.pt` files preserve camera
  RGB, tactile images/depth, joints, and actor poses for offline inference replay.

Video and standard `metadata.json` remain in the parent evaluation directory.
Recording adds synchronization/I/O and changes wall-clock speed, not simulated
action timing. These observation files are local trusted artifacts; do not load
untrusted pickle-based `.pt` files with `weights_only=False`.

To run only the other five tasks with the same recording, without rerunning
`lift_can` or promoting successful tasks to 100 episodes:

```bash
source scripts/server_env.sh
python -u scripts/eval_hypernet_available_gpus.py --gpus 3 4 6 \
  --tasks lift_bottle insert_HDMI pull_out_key put_bottle_in_shelf grasp_classify \
  --episodes 10 --start-seed 1000000 --max-seed 1000099 \
  --promote-episodes 0 --debug-record --debug-snapshot-every 25 \
  --min-memory-headroom-gib 12 --launch-spacing-seconds 120 \
  --output .runtime/logs/other-five-fixed-10-$(date -u +%Y%m%d-%H%M%S)
```

Workers keep eight CPU cores per simulator and use one numerical-library thread.
The launcher raises its own open-file limit to 65535. `UNIVTAC_NUM_THREADS`
overrides the defaults after sourcing the server environment. The scheduler
waits for the configured **cgroup** memory headroom before launching another
worker; empty GPU memory does not imply unlimited host memory. Task selection
and debug recording are also available on the serial worker via `--tasks`,
`--debug-record`, and `--debug-snapshot-every`.

### Independent 100-episode follow-up

After the corrected five-task screening, the user requested 100 valid episodes
for each of `lift_bottle`, `insert_HDMI`, `pull_out_key`,
`put_bottle_in_shelf`, and `grasp_classify`. `lift_can` is not rerun in this
follow-up, and the two permanently excluded tasks remain excluded. The new
run uses seeds starting at `1010000`, so the earlier ten-episode scores are not
pooled with these independent results. Invalid seeds can be replaced up to
`1010999`.

The scheduler started on October 14, 2026 at 11:10:29 UTC. Run metadata,
preflight and simulator logs are under
`eval_result/hypernet-100-20261014-111029/`; the repository-root `results.md`
is updated atomically every 30 seconds and retains the final status when the
scheduler exits. Standard videos and full debug records remain under each
task's `eval_result/ACT/<task>/deploy/<timestamp>/` directory. A running report
is not a finished 100-episode score.

```bash
source scripts/server_env.sh
python -u scripts/eval_hypernet_available_gpus.py --gpus 3 4 6 \
  --tasks insert_HDMI put_bottle_in_shelf lift_bottle pull_out_key grasp_classify \
  --episodes 100 --start-seed 1010000 --max-seed 1010999 \
  --promote-episodes 0 --debug-record --debug-snapshot-every 25 \
  --min-memory-headroom-gib 12 --launch-spacing-seconds 120 \
  --results-markdown "$PWD/results.md" \
  --output eval_result/hypernet-100-$(date -u +%Y%m%d-%H%M%S)
```

This example refuses to overwrite an existing root report: preserve or rename
it before a later fresh run. The current run is detached from the terminal;
its scheduler PID is in the run directory's `scheduler.pid`. Use
`eval_result/hypernet-100-latest.txt` to locate the run rather than starting a
second scheduler. Long tasks are scheduled first, with the remaining two
tasks picked up as cards finish. Only the previously authorized GPUs 3, 4,
and 6 are eligible; no other users' jobs are stopped.

### October 15: complete the six-task 100-episode table

The five-task run finished on October 14 at 18:14:26 UTC. On October 15 the
user requested the remaining `lift_can` task, also with 100 valid episodes.
The follow-up started at 02:19:14 UTC on the only idle authorized card,
physical GPU 4. It uses seeds starting at `1010000`, full ACT debug recording,
and the corrected scene-query/tactile setup. The earlier `lift_can` 2/10
screening is not counted toward these 100 episodes.

The scheduler reuses the five completed 100-episode results without rerunning
them, then fills the `lift_can` row in the repository-root `results.md`.
The previous root report is archived as `results.previous.md` inside
`eval_result/hypernet-six-100-20261015-021914/`, which also holds the new
scheduler and worker logs. `eval_result/hypernet-six-100-latest.txt` points to
this follow-up; `eval_result/hypernet-100-latest.txt` still identifies the
original five-task run. Reused task rows retain their original GPU, simulator
log, reset-error exclusions, and run timestamps.

When deliberately updating an existing Markdown report, pass
`--overwrite-results-markdown` alongside `--results-markdown`; after acquiring
the scheduler lock and validating the reuse report, the scheduler archives the
existing Markdown into its fresh output directory before replacing it. Without
this explicit flag, the overwrite guard remains in effect.

## Environment and storage

From the repository root:

```bash
source scripts/server_env.sh
```

The environment is isolated in `.venv`. CUDA 12.4 build tools, downloaded
user-space graphics libraries, build artifacts, caches, and setup logs live in
`.runtime`. Nothing requires replacing the host NVIDIA kernel driver or changing
another project's environment. `.localrc.sh` loads the same settings.
Video encoding uses the existing `imageio-ffmpeg` package: sourcing the environment
creates a local `ffmpeg` symlink in `.runtime/bin`. The evaluation launcher checks
for the required `libx264` encoder before starting the simulator.

The container originally contained zero-byte NVIDIA graphics libraries. The local
graphics libraries match the host's **550.120** driver; `VK_ICD_FILENAMES` and
`LD_LIBRARY_PATH` select them only in this environment. If the host driver is
upgraded, these local libraries must be refreshed to match before evaluating.

Only `checkpoints/encoder.pth` and `checkpoints/lift_can/univtac/` are downloaded
under `data/` (about **548 MB**, decimal). No demonstration or contact dataset is
needed for this evaluation. The release revision and verified SHA-256 values are
recorded in `.runtime/checkpoint-manifest.json`. The original release evaluation
log is `data/checkpoints/lift_can/univtac/log.log`, not a result from this server.

The bundled robot/sensor files must be real assets, not Git LFS pointer text.
This server has hydrated **108 assets (237 MB)** from the official repository,
verifying each file's size and SHA-256 against its pointer. The manifest is
`.runtime/server-assets-manifest.json`. To hydrate a fresh checkout:

```bash
source scripts/server_env.sh
python scripts/fetch_server_assets.py
```

The helper uses checkout-local Git LFS filters and `.git/info/attributes`, and
refreshes index stat entries only when cleaned contents match existing index
objects. Downloading assets does not stage content changes. It keeps at least
100 GiB free after allowing for the LFS object cache; it does not fetch demos.

`scripts/requirements-server.txt` pins the evaluation dependencies. Isaac Lab is
checked out at `v2.1.1`; cuRobo uses
`0a50de1ba72db304195d59d9d0b1ed269696047f`. The vcpkg registry checkout is
`f9b54c1c539dda8d61c3001bb30eb9f0c5032086`; the older registry checkout lacks the
required `cpptrace` version. The TacEx UIPC build excludes examples, benchmarks,
and native test executables and explicitly uses the environment's Python.
Builds target the RTX 3090's SM 8.6 and limit compilation parallelism.
The tinygltf overlay in `scripts/vcpkg-overlay/` pins the official 2.9.6 release
commit (`26422192e2908a562b641175dde18489824e609e`) and its archive SHA-512;
the historical vcpkg tag-archive checksums no longer match the downloaded files.
Checksum verification remains enabled.

Avoid running the upstream all-in-one installer blindly on this shared server:
it also starts a large RL test and modifies shell configuration. Avoid deleting
other projects' caches to make room. Evaluation videos/results accumulate in
`eval_result/`; monitor `df -h .` during long runs.

## Check the official policy without simulation

```bash
source scripts/server_env.sh
python scripts/smoke_release_policy.py --device cpu
```

This loads the released policy and normalization statistics, uses the released
two-camera training configuration, checks finite 8-D actions over multiple
synthetic observations, and verifies reset. Its JSON report is
`.runtime/logs/checkpoint-smoke.json`. This is an inference smoke test, **not a
benchmark success-rate measurement**.

## Run actual evaluation

### Persistent six-task evaluation scope

On October 13, 2026, the user requested that subsequent evaluations **exclude
`insert_hole` and `insert_tube`**. Both tasks failed initialization motion planning
for all six tested seeds before the policy could control simulation. Do not
include them in future suites unless the user explicitly changes this decision.

The complete evaluation scope is `lift_can`, `lift_bottle`, `insert_HDMI`,
`pull_out_key`, `put_bottle_in_shelf`, and `grasp_classify`, with **10 valid
episodes per task** by default. Use the downloaded HyperNet runs, not the older
official baseline checkpoint:

```bash
source scripts/server_env.sh
python -u scripts/eval_hypernet_available_gpus.py --episodes 10 \
    --output .runtime/logs/1013-hypernet-10-eval-$(date -u +%Y%m%d-%H%M%S)
```

The user reduced the scope from 100 to 10 episodes per task and authorized all
available GPUs. The original scheduler checked only free memory and utilization;
the current scheduler requires no existing compute processes, at least
20000 MiB free, and at most 10% utilization, assigning one task to each. It never
stops other jobs. New GPUs
that become available can take pending tasks. The serial worker is still
`scripts/eval_hypernet_suite.py`; its default is also 10 episodes. `summary.json` is refreshed every
30 seconds with completed episodes, successes, error seeds, and result/video
paths. Each task has a CPU inference preflight and its own simulator log. Seeds
start at `1000000`; invalid/error episodes are excluded and subsequent seeds
are tried, up to `1001999`. Exhausting that bound without 10 valid episodes is
reported as incomplete, never as a completed benchmark. A per-task 18-hour
timeout and a 100-GiB free-disk guard stop only the suite's own simulator process
group. A GPU-specific suite lock prevents duplicate suite launches. Existing
reports are not overwritten. Runs still use the launcher's startup GPU-memory
guard; a failed preflight remains visible in the summary.

The superseded 100-episode-per-task run started on October 13, 2026 at 10:53 UTC
on physical GPU 3 and was stopped at the user's request after `lift_can` had
completed 21 episodes, all failed. Its preserved report directory is
`.runtime/logs/1013-hypernet-full-eval-20261013-105320/`. Consult `summary.json`
for historical status and `runner.log` for per-task progress; this run was not
completed. The replacement scheduler reuses the first 10 completed `lift_can`
episodes (seeds `1000000` through `1000009`), rather than rerunning them.
`.runtime/logs/hypernet-full-eval-latest.json` records
the latest launch directory and runner PID. Simulator results and videos remain
under the `eval_result/ACT/` directories listed in the live report.

The replacement 10-episode run started at 11:31 UTC on October 13, 2026, in
`.runtime/logs/1013-hypernet-10-eval-20261013-113152/`. It uses the available-GPU
scheduler and preserves the original checkpoints and task success criteria.
The first 10 `lift_can` episodes had seven early stops for in-hand displacement
over 5 cm, one early stop for tactile minimum depth below 20, and two failures
at the 300-action limit. No rollout exceptions were logged. Details are in
`lift_can-first10-diagnostic.json`; these termination reasons do not establish
the underlying cause of the model's failed trajectories.

### October 14 staged evaluation

The user requested a fresh screening of the six included HyperNet tasks on
physical GPUs **3, 4, and 6**, with **10 valid episodes per task**. Only tasks
with a completed screening and at least one success advance to a separate
**100-episode** evaluation. `insert_hole` and `insert_tube` remain excluded.
Previous October 13 results are not reused in this new run.

```bash
source scripts/server_env.sh
python -u scripts/eval_hypernet_available_gpus.py --gpus 3 4 6 \
    --episodes 10 --promote-episodes 100 \
    --output .runtime/logs/hypernet-staged-$(date -u +%Y%m%d-%H%M%S)
```

The scheduler checks that a candidate GPU has no compute processes, at least
20000 MiB free, and low utilization. It rechecks before assigning pending work;
this is not a reservation against other users launching jobs later. Starts are
spaced by 60 seconds, and new workers wait if cgroup memory headroom is below
8 GiB. Each worker has an eight-CPU affinity and caps simulator worker threads
at eight. Startup or missing-progress timeouts stop a worker after 600 seconds
without initialization/progress, rather than leaving it hanging indefinitely.
These controls do not change checkpoints, task dynamics, or success criteria.

`results.md` and `summary.json` in the output directory update every 30 seconds.
Screening uses seeds starting at `1000000`; promoted tasks independently use
seeds starting at `1010000`. The two stages have separate success counts and
denominators. A zero-success completed screening does not trigger the larger
run; initialization/runtime errors are marked incomplete, not as a 0% result.
The latest launch is recorded in `.runtime/logs/hypernet-full-eval-latest.json`.

The fresh staged run started at 04:30 UTC on October 14, 2026. Its live Markdown
report is `.runtime/logs/hypernet-staged-20261014-043026/results.md`; machine-readable
progress is `summary.json` in the same directory. All three selected cards had
no compute processes and approximately 24 GiB free when checked before launch.
The run starts in detached background processes and must not be described as
completed until the report says so.

### Single-task commands

Inspect the shared GPUs first; do not stop another user's processes:

```bash
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
timeout --kill-after=30s 1200s bash scripts/server_eval.sh GPU_ID \
    --total_num 1 --start_seed 1000000 --max_seed 1000000
```

Replace `GPU_ID` with a physical GPU index. The launcher requires at least
**100 GiB free disk** and **12000 MiB free GPU memory** at startup. These are
preflight guards, not reservations. Use an unmasked shell (`CUDA_VISIBLE_DEVICES`
must be unset) so the physical GPU selection is unambiguous. The launcher exposes
only the selected GPU to CUDA (as `cuda:0`) and explicitly selects its physical
Vulkan index for rendering. The policy, renderer, and physics use that same GPU;
multi-GPU rendering and livestreaming are disabled. Cameras remain enabled for
policy observations. This CUDA isolation prevents the simulator's automatic
P2P validation from allocating on other users' occupied GPUs. It does not change
the host IOMMU configuration.
`--max_seed` is inclusive. The bounded smoke command also force-terminates its
own process group if simulator shutdown hangs; it does not target other users'
jobs. Choose a larger timeout for full benchmark runs.

For a 100-episode run, omit the single-seed bound:

```bash
bash scripts/server_eval.sh GPU_ID --total_num 100
```

The deployment configuration is `policy/ACT/deploy_release_lift_can.yml`. Missing
release checkpoints or statistics fail immediately instead of evaluating random
weights. Results from the real simulator are written under `eval_result/ACT/`.
Do not initially use `parallel_eval.sh`: its processes multiply GPU memory,
rendering load, and result storage.

## Evaluate a training-server run

Pulling the training-server source does not transfer its trained weights. Copy
the selected task's exported checkpoint directory to this server. It must contain
`policy_last.ckpt`, `dataset_stats.pkl`, and `resolved_config.yml`. Keep those
three files from the same run; checkpoints and statistics are ignored by Git.

Before launching simulation, check strict checkpoint loading and finite actions
without occupying a GPU:

```bash
source scripts/server_env.sh
python scripts/smoke_release_policy.py --device cpu --task lift_can \
    --run-dir checkpoints/1013ACTHyperNet/lift_can \
    --output .runtime/logs/trained-lift-can-smoke.json
```

Use a completed directory, not one with a `policy_last.ckpt.part` transfer in
progress. The `checkpoints/` directory is ignored by Git. This synthetic check
does not measure rollout success or verify every task's simulator assets.

The launcher also accepts explicit task, task configuration, and deployment
configuration arguments. For a copied `lift_can` run, start with one bounded
episode:

```bash
export ACT_RUN_DIR=/absolute/path/to/copied/lift_can/run
timeout --kill-after=30s 1200s bash scripts/server_eval.sh GPU_ID \
    lift_can demo ACT/deploy \
    --total_num 1 --start_seed 1000000 --max_seed 1000000
```

Use `ACT/deploy`, not `ACT/deploy_release_lift_can`, for this command: the release
configuration explicitly selects the official checkpoint directory. The task
must match the copied run, and its simulator assets must be hydrated. Only
`lift_can` simulator rollouts, using official and transferred HyperNet weights,
have been verified on this server so far.

Deployment uses the run's resolved architecture, including HyperNet settings,
and loads the full policy strictly. Training-machine tactile checkpoint paths
are cleared and visual pretrained-weight downloads are disabled because the
full policy already contains both encoders. The published release without a
resolved config remains supported through its explicit `train_config_name`.
Missing run configs fail rather than silently choosing a different architecture.

## Training checkpoint preflight on October 13, 2026

After integrating training source commit `1a4ac44`, all eight tasks in
`checkpoints/1013ACTHyperNet/manifest.json` passed size and SHA-256 verification
for their policy, normalization statistics, and resolved config: **24 files**.
The tasks are `lift_can`, `lift_bottle`, `insert_HDMI`, `insert_hole`,
`insert_tube`, `pull_out_key`, `put_bottle_in_shelf`, and `grasp_classify`.

Every complete task policy loaded strictly with HyperNet enabled and produced
three finite eight-dimensional actions from synthetic observations on CPU.
Policy reset passed without initializing CUDA. Single/dual-camera HyperNet
checks also passed using published tactile weights and cached visual pretrained
weights, with reduced Transformer settings solely for bounded validation.
Seven deployment regression cases and five launcher cases covered config
selection, missing artifacts, observation aliases, GPU selection, and capacity
guards. Python compilation, shell syntax, patch whitespace, and installed
package compatibility checks passed.

The combined preflight report is
`.runtime/logs/post-merge-evaluation-preflight.json`; per-task inference reports
are `.runtime/logs/post-merge-trained-<task>-smoke.json`. These checks establish
checkpoint/inference compatibility, not simulator success rates for eight tasks.

## Trained HyperNet rollout on October 13, 2026

The transferred `checkpoints/1013ACTHyperNet/lift_can` policy completed one real
headless simulator episode on physical GPU 3, seed **1000000**, with exit status
0. It executed **300 policy actions / 486 simulation steps** in about
**152 seconds**, reporting **0/1 successes**. This confirms the trained policy's
evaluation pipeline; one failed episode is not an overall benchmark score.

Results are under `eval_result/ACT/lift_can/deploy/2026-10-13_08:16:18/`. The
persisted `log.log` includes the final result, and `metadata.json` records the
completed failed episode. The 960-by-320 H.264 video has 150 frames at 10 fps;
full decoding passed. The machine-readable summary is
`.runtime/logs/post-merge-trained-lift-can-eval.json`, with the simulator log in
`.runtime/logs/post-merge-trained-lift-can-eval.log`.

The simulator still emits initial tactile-pose SVD/NaN and USD/physics warnings,
as in the official-policy smoke test. They did not abort this run. No full
100-episode benchmark or other task's trained-policy rollout was started.

## Eight-task HyperNet evaluation on October 13, 2026

The complete `checkpoints/1013ACTHyperNet/` bundle was evaluated serially on
physical GPU 3 using Isaac Sim 4.5, `demo`, and `ACT/deploy`. All eight policies
passed CPU inference/reset preflight with strict checkpoint loading, HyperNet
enabled, and finite eight-dimensional actions.

This is a bounded pipeline evaluation, **not a 100-episode benchmark**:

| Task | Valid policy episodes | Successes | Seed / outcome |
| --- | --- | --- | --- |
| `lift_can` | 1 | 0 | `1000000`; 300 policy simulation steps |
| `insert_HDMI` | 1 | 0 | `1000000`; 600 policy simulation steps |
| `lift_bottle` | 1 | 0 | `1000000`; 500 policy simulation steps |
| `pull_out_key` | 1 | 0 | `1000000`; early stop after 117 policy simulation steps |
| `put_bottle_in_shelf` | 1 | 0 | `1000000`; 300 policy simulation steps |
| `grasp_classify` | 1 | 0 | `1000000`; 300 policy simulation steps |
| `insert_hole` | 0 | N/A | Initialization motion planning failed for `1000000` through `1000005` |
| `insert_tube` | 0 | N/A | Initialization motion planning failed for `1000000` through `1000005` |

The evaluator previously continued after a failed initialization planner,
counting policy calls without physics stepping as a failed policy episode and
writing a video with no frames. It now rejects such resets before policy
inference and excludes them from the episode denominator. An exhausted bounded
seed range logs `Final Result: no valid policy episodes completed.` instead of
dividing by zero. Check the persisted final-result log rather than relying only
on the simulator shutdown exit status. The original `insert_hole` attempt is
retained in the report but excluded from the six valid policy episodes.

The machine-readable report is
`.runtime/logs/1013-hypernet-eval-20261013-084432/summary.json`. That directory
also contains per-task CPU reports, simulator logs, replacement-seed logs,
`evaluator-regression.json`, and `video-validation.json`. All six valid-episode
H.264 videos passed full decoding. Original logs, metadata, scenes, and videos
remain under the corresponding `eval_result/ACT/<task>/deploy/<timestamp>/`
directories listed in the report. Initialization failures and the observed
failed trajectories need investigation before launching a full benchmark;
these single-seed results do not estimate overall model performance.

## Verified on October 13, 2026

The official `lift_can/univtac` checkpoint completed one real headless simulator
episode on physical GPU 3, seed **1000000**, with exit status 0. It executed
**209 policy actions / 395 simulation steps** in about **116 seconds**. The task
reported **0/1 successes**, stopping when the object moved too far in hand. This
checks the evaluation pipeline; one failed episode is not a benchmark score or
an estimate of the released model's overall performance.

The result directory is
`eval_result/ACT/lift_can/deploy_release_lift_can/2026-10-13_07:19:11/`.
Its metadata and log record the failure reason; the 960×320 H.264 video contains
104 frames at 10 fps, with both camera views and tactile rendering. Full video
decoding passed. The summary is `.runtime/logs/release-eval-smoke.json` and the
full simulator log is `.runtime/logs/release-eval-smoke.log`.

The bundled code/assets emit initial tactile-pose SVD/NaN and USD material/physics
warnings. They did not abort this episode, but this smoke test does not establish
that all auxiliary observation fields are numerically valid or that every task
is ready. Only the tested task's weights were downloaded.

The environment, local runtime, checkpoint files, hydrated assets, and local LFS
cache occupy approximately **20.3 GiB** together. The shared filesystem had about
**285 GiB available (98% used)** after this test; this changes with other jobs.
No other users' files or processes were removed. Package compatibility,
Python compilation, shell syntax, CPU policy inference/reset, and patch
whitespace checks passed. Exact installed versions are recorded in
`.runtime/environment.freeze.txt`.
