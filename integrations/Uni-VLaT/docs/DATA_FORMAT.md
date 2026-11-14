# Data Format

## Training input

The adapters primarily consume LeRobot-style datasets:

- `meta/info.json`: features, counts, and file layout.
- `meta/modality.json`: modality field mappings.
- `meta/tasks.jsonl`: language instructions.
- Episode Parquet files and synchronized videos.

Use the selected backbone's preprocessing and normalization pipeline.

## Tactile observations

The raw representation contains three streams: vest, left sleeve, and right sleeve, each with 256 wire-order readings. Values are sensor counts, not calibrated force or pressure. Region selection, masking, pooling, and temporal encoding are task-specific.

## State and action

The included RDT/CogACT configurations use a 46-dimensional state and a 78-dimensional action carrier: 64 SONIC motion-token dimensions followed by 14 hand placeholders. The robot has no physical hands. Motion tokens are not joint angles.

## OXT export

The published OXT dataset uses a separate Zarr schema. It is not a drop-in replacement for the LeRobot training input. A validated OXT-to-training conversion is not included.

Datasets and model weights are separate downloads with their respective licenses.
