# RDT and CogACT

The adapters retain the SONIC 46-D state and 78-D action interface. Only the first 64 action dimensions control whole-body motion; hand fields are placeholders. Auxiliary tactile/state/vision targets are absolute.

## Prepare data

Use a LeRobot dataset, not the OXT submission Zarr. Select the matching contract from `adapters/experiment_configs/`. The audit checks all frames and videos, task instructions, tactile ranges, and the retained dataset counts. It computes statistics using training episodes only. It does not modify source data.

```bash
# Use the selected backbone environment; run from the repository root.
export PYTHONPATH="$PWD/adapters"
python -m training.rdt_cogact_ours.prepare_data \
  --task sweep --dataset /workspace/data/desk_sweep_merged_clean \
  --reference adapters/experiment_configs/rdt_cogact_sweep_ours_20260926/training_contract.json \
  --out /workspace/assets/sweep
python tools/verify_dataset.py \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep
```

Other task keys are `back_push_walk`, `hug`, `basket_loading`, and `composed`. Use an empty audit output directory. A different dataset version requires an explicit recipe update, not bypassing validation.

## Pretrained assets

Install `huggingface_hub` in the chosen environment and authenticate if required by the upstream provider. Downloads are pinned to the revisions expected by the trainers; file sizes and upstream Git/LFS hashes are checked before writing verification markers.

```bash
# RDT assets
python tools/download_pretrained.py --models /workspace/models \
  --asset rdt-1b --asset t5-v1_1-xxl --asset siglip-so400m-patch14-384

# CogACT assets
python tools/download_pretrained.py --models /workspace/models \
  --asset CogACT-Base --asset cogact-tokenizer-openvla
```

These are large downloads. Check available space first. The CogACT tokenizer download includes only tokenizer/config files from OpenVLA, not OpenVLA weights. Respect each provider's license.

## Cache and train

From the repository root, set `PYTHONPATH="$PWD/adapters"` and use absolute paths below. Cache jobs can be partitioned with `--rank` and `--world-size`; all ranks must finish before `--finalize`.

RDT:

```bash
python -m training.rdt_cogact_ours.cache_rdt \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --models /workspace/models --out /workspace/cache/sweep-rdt --world-size 1
python -m training.rdt_cogact_ours.cache_rdt \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --models /workspace/models --out /workspace/cache/sweep-rdt --finalize
python -m torch.distributed.run --standalone --nproc-per-node 4 \
  --module training.rdt_cogact_ours.train_rdt \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --models /workspace/models --features /workspace/cache/sweep-rdt \
  --rdt-repo "$PWD/training/rdt" --output /workspace/outputs/rdt-smoke --smoke
```

CogACT:

```bash
python -m training.rdt_cogact_ours.cache_cogact \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --repo "$PWD/training/cogact" --openvla-repo "$PWD/training/cogact_openvla" \
  --out /workspace/cache/sweep-cogact --world-size 1
python -m training.rdt_cogact_ours.cache_cogact \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --repo "$PWD/training/cogact" --openvla-repo "$PWD/training/cogact_openvla" \
  --out /workspace/cache/sweep-cogact --finalize
python -m torch.distributed.run --standalone --nproc-per-node 4 \
  --module training.rdt_cogact_ours.train_cogact \
  --dataset /workspace/data/desk_sweep_merged_clean --assets /workspace/assets/sweep \
  --models /workspace/models --images /workspace/cache/sweep-cogact \
  --repo "$PWD/training/cogact" --openvla-repo "$PWD/training/cogact_openvla" \
  --output /workspace/outputs/cogact-smoke --smoke
```

After a successful smoke test, repeat the matching training command without `--smoke` and with a new output directory. Keep the same GPU count and micro-batch size. The trainers reject changed source/configuration or missing validation records. Four- and eight-GPU single-node layouts are supported by these entry points; their default contracts specify 50K steps.
