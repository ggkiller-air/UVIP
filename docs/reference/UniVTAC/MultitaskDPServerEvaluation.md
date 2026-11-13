# Multitask DP on the evaluation server (2026-10-20)

The user explicitly requested all eight tasks, including `insert_hole` and
`insert_tube`, with ten valid episodes each. This supersedes the earlier
six-task scope for this run. Use final epoch 600, EMA, full sensors, FP32, and
the checkpoint's original 100 DDPM inference steps.

Git was fast-forwarded from `1a4ac44` to `9f8ab3d`. The pre-existing server
changes were restored without conflicts and are still uncommitted.
`stash@{0}` (`pre-pull-server-changes-20261020`) and
`.runtime/git-backups/pre-pull-20261020.patch` retain backups. Repository-local
LFS hooks now call the existing `.runtime/sysroot/usr/bin/git-lfs` by absolute
path, fixing post-merge failures when the server environment is not sourced.

The full ModelScope bundle is downloaded directly, with proxy bypass, to
`checkpoints/20261020_MultitaskDP/`. Its pinned ModelScope revision is
`f3dfdfa15121b10ae2b544eeaa11e380ddaf2fcd`. Files become visible under their final
names only after size and SHA256 verification against the repository API.
The manifest and `SHA256SUMS` are retained with the bundle. The deployment
overlay preserves the identical training implementation and adds the official
adapter, deployment YAML, and interface tests.

Policy dependencies are isolated in `.runtime/multitask-dp-deps`:
diffusers 0.11.1, huggingface-hub 0.25.0, transformers 4.42.3, and tokenizers
0.19.1. The existing Isaac, Torch, torchvision, and NumPy installations are
unchanged. The scheduler supplies this directory on `PYTHONPATH` only to DP
workers. All six supplied CPU adapter interface tests passed.

The scheduler uses `scripts/server_eval.sh` and the existing corrected tactile
environment. It checks for entirely idle GPUs, assigns eight CPU cores per
worker, uses one numerical-library thread, spaces launches by 90 seconds, and
checks cgroup RAM headroom. It does not stop other users' GPU jobs.

```bash
source scripts/server_env.sh
python -u scripts/eval_multitask_dp_available_gpus.py \
  --bundle checkpoints/20261020_MultitaskDP --epoch 600 --episodes 10 \
  --start-seed 1000000 --max-seed 1000099 \
  --output eval_result/multitask-dp-600-10-NEW_RUN
```

`eval_result/multitask-dp-latest.txt` points to the current run. Its
`summary.json` and `results.md` update every 15 seconds. Each task has a
simulator log; original metadata and videos are under
`eval_result/multitask_dp/<task>/deploy/<timestamp>/`. The previous ACT reports
are preserved.

Reset and runtime exceptions do not count as policy failures. A task that
cannot produce ten valid rollouts within the hundred candidate seeds is marked
incomplete, retaining the errors for diagnosis. A finished simulation result
is retained if only simulator shutdown hangs. Do not report running or
incomplete tasks as completed ten-episode scores.

## GPU timestep correction

The initial run `multitask-dp-600-10-20261020-144902` uncovered a deployment
error before any valid policy episode: diffusers emits CPU scalar timestep
tensors, while the U-Net's timestep encoder parameters are on CUDA.
`ConditionalUnet1D.forward` now moves timestep tensors to the sample device
before embedding. This preserves checkpoint parameters, schedule values,
network topology, and training behavior (training timesteps already use the
sample device). The initial exception records are retained and are not scores.

`scripts/smoke_multitask_dp.py` checks the actual epoch-600 EMA model on a GPU,
including equivalence of CPU/device/integer timestep inputs, three complete
100-step DDPM predictions through the adapter, finite actions, queue history,
and reset. Its report is `.runtime/logs/multitask-dp-real-gpu-smoke.json`.
This complements the mocked interface tests; it is not a simulator benchmark.

The next run exposed a separate issue after valid first episodes: wrapping the
whole adapter `eval` call in PyTorch `inference_mode` caused Isaac Lab state
created during `task.take_action` to become an inference tensor. On the next
episode's reset, Isaac Lab correctly tried to mutate that state and PyTorch
rejected it. The adapter now uses `no_grad` for the call, leaving model output
and weights unchanged while permitting simulator state updates. The interface
test asserts the simulator call is outside inference mode. The affected run is
retained as `multitask-dp-600-10-20261020-151348`; its incomplete scores are
not pooled with the fresh run.
