# Experiment Configuration

## Tasks

| Public name | Internal identifiers |
|---|---|
| Back-Tap Walking | `back_push`, `back_tap` |
| Table Sweeping | `sweep` |
| Basket Loading | `basket_loading` |
| Human–Robot Hugging | `hug` |
| Composed Cleanup | `composed` |

Read language instructions from the selected dataset's metadata. Basket Loading and Composed Cleanup have revised datasets, including a corrected Composed instruction; versions are not interchangeable.

## Prediction targets

| Implementation | Target configuration |
|---|---|
| GR00T | Experiment-specific: all-delta, mixed, and all-absolute variants exist |
| Included OpenPI checked launchers | `use_delta_targets=False` |
| RDT/CogACT Uni-VLaT adapters | Tactile, state, and vision: absolute |

RDT/CogACT task configurations use auxiliary weights of **0.05 / 0.005 / 0.005** for tactile / state / vision. These settings do not identify a GR00T main-table checkpoint.

The retained GR00T defaults include `lambda_tactile=0.5`. Select explicit experiment overrides rather than treating defaults or folder names as paper settings.

## Required fields

Record the following for each experiment:

- Dataset version, instruction, train/validation split, and normalization source.
- Target types for each modality, predictor input, and pre-/post-DiT location.
- Temporal encoder, history and future offsets, sensor masks, pooling axes, and encoder type.
- Auxiliary weights, EMA settings, state/action dimensions, and action chunk length.
- Pretrained model and source revisions, effective batch size, training steps, and checkpoint interval.

The five RDT/CogACT task contracts are in `adapters/experiment_configs/`. They describe training settings; runtime validation is environment-specific.
