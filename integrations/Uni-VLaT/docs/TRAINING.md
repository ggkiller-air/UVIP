# Training

Use a separate environment for each backbone. Dependency versions are specified within each component.

## Components

Paths are relative to `training/`, unless stated otherwise.

| Backbone | Main entry points | Dependency files |
|---|---|---|
| GR00T | `gr00t/gr00t/experiment/launch_finetune.py` | `pyproject.toml`, `uv.lock` |
| π0.5 | `openpi/scripts/train.py` | `pyproject.toml`, `uv.lock` |
| DiT4DiT | `dit4dit/DiT4DiT/`, `dit4dit/examples/Real_G1/` | `pyproject.toml`, `requirements.txt` |
| Diffusion Policy | `diffusion_policy/train.py`, `diffusion_policy/configs/` | `requirements-sonic.txt`, `conda_environment.yaml`, `setup.py` |
| StarVLA | `starvla/examples/Sonic/train_files/` | `pyproject.toml`, `requirements.txt` |
| RDT | `rdt/models/rdt_runner.py` | `requirements.txt`, `requirements_data.txt` |
| CogACT | `cogact/action_model/`, `cogact/vla/`, `cogact_openvla/prismatic/` | Each component's `pyproject.toml` |

The RDT/CogACT Uni-VLaT implementations are in `adapters/training/rdt_cogact_ours/`. From `adapters/`, the training module entry points are:

- `training.rdt_cogact_ours.train_rdt`
- `training.rdt_cogact_ours.train_cogact`

Use the distributed launcher appropriate to the selected trainer.

## Before training

1. Prepare the [dataset](DATA_FORMAT.md), pretrained weights, and normalization statistics.
2. Set data, model, output, and asset paths explicitly.
3. Check the effective [experiment configuration](CONFIGURATION.md), including each prediction target.
4. Run a short forward/backward and checkpoint save/restore test before a full run.

RDT/CogACT trainers require dataset and pretrained-asset checks plus distributed smoke-test records. Generate these in the current environment.

The OpenPI examples in `reference_launchers/tools/` include task-specific normalization and configuration assertions. Set `UNIVLAT_WORKSPACE` to a workspace containing `data/` and `models/`; the source defaults to the bundled `training/openpi/`. `OPENPI_REPO` can override that source path. `HF_LEROBOT_HOME`, if set, must equal `UNIVLAT_WORKSPACE/data`.

## Environment setup

On a CUDA-compatible Linux host, use the retained lockfiles for GR00T and OpenPI:

```bash
# From the repository root; create separate environments.
(cd training/gr00t && uv sync --frozen --python 3.10)
(cd training/openpi && uv sync --frozen --python 3.11)
```

These commands may download large dependencies. GR00T's ARM wheel paths require separately supplied platform wheels; the release does not include them. For the other backbones, use their dependency files in separate environments. Do not install all components into one environment.

DiT4DiT pins a Cosmos-compatible diffusers revision in `requirements.txt`. Point the Cosmos model setting at a downloaded model directory and obtain any gated access directly from the provider.

## GR00T target selection

The named mode is authoritative. Set it explicitly along with the loss weights:

| Mode | Tactile target | State/vision targets |
|---|---|---|
| `jepa_tactile_absolute` | Absolute | Delta |
| `jepa_absolute` | Absolute | Absolute |
| `jepa` | Delta | Delta |

For example, the following selects mixed targets; it does **not** identify a historical main-table checkpoint:

```bash
cd training/gr00t
uv run --frozen python -m gr00t.experiment.launch_finetune \
  --base-model-path /path/to/pretrained-gr00t \
  --dataset-path /path/to/lerobot-dataset \
  --embodiment-tag unitree_g1_sonic \
  --tactile-mode jepa_tactile_absolute \
  --predictor-tactile-source post_dit \
  --tactile-history-length 4 \
  --tactile-preprocess-config /path/to/task-preprocessing.json \
  --lambda-tactile 0.05 --lambda-state 0.005 --lambda-vision 0.005 \
  --num-gpus 4 --max-steps 50000 --save-steps 10000 \
  --output-dir /path/to/new-output
```

Choose encoder type, sensor mask, pooling axes, dataset version, and other optimization settings from the intended experiment. They must not be inferred from a checkpoint directory name.

## OpenPI task example

From the repository root, after preparing base parameters and the LeRobot dataset:

```bash
export UNIVLAT_WORKSPACE=/path/to/workspace
training/openpi/.venv/bin/python reference_launchers/tools/train_pi05_task_absolute_checked.py \
  --task sweep --run sweep_ours_absolute_30k --prepare-only
training/openpi/.venv/bin/python reference_launchers/tools/train_pi05_task_absolute_checked.py \
  --task sweep --run sweep_ours_absolute_30k
```

This launcher uses 8 GPUs, 30K updates, global batch 64, and all-absolute auxiliary targets. The preparation stage validates real batches and writes a configuration fingerprint. The Hug normalization-specific launcher is retained separately. The older Back-Tap launcher computes normalization over all episodes; it is a historical reference, not a train-only normalization recipe.

See [RDT and CogACT](RDT_COGACT.md) for dataset preparation, pretrained assets, caches, and distributed smoke-test gates.

## Reproducibility

`SOURCE_MANIFEST.json` records component revisions and file hashes. GR00T uses the recovered training-server source; alignment with individual deployment checkpoints requires verification. Validated end-to-end paper recipes and clean-install tests are pending.
