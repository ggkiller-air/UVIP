# Uni-VLaT

Code for tactile-conditioned whole-body robot learning: data collection, policy training, and deployment on a Unitree G1 without physical hands.

[Project website](https://ggkiller-air.github.io/Uni-VLaT/)

This copy is maintained inside the UVIP repository. The native/taconly GR00T
Teachers, archived-Teacher scoring, and UVIP Student workflows are documented
in [UVIP training](docs/UVIP.txt). Run their launchers from this directory;
`training/gr00t/examples/uvip/env.sh` derives the source root from its location.
Datasets, pretrained weights, and training outputs remain external.

## Code organization

| Directory | Contents |
|---|---|
| `collection/` | PICO teleoperation, camera and tactile streaming, trajectory recording, and SONIC control |
| `training/` | GR00T, OpenPI (π0.5), DiT4DiT, Diffusion Policy, StarVLA, RDT, and CogACT |
| `adapters/` | RDT/CogACT tactile-learning modules, tests, and task configurations |
| `reference_launchers/` | Configurable collection and OpenPI launch examples |

## Getting started

1. Read [Data Collection and Deployment](docs/COLLECTION.md) or [Training](docs/TRAINING.md).
2. Prepare the selected component's environment and external assets.
3. Match the dataset and model settings using [Data Format](docs/DATA_FORMAT.md) and [Experiment Configuration](docs/CONFIGURATION.md).
4. Check source integrity from this directory:

```bash
python3.11 tools/verify_candidate.py
python3.11 -m unittest discover -s tests -v
```

See [Validation](docs/VALIDATION.md) for the scope of release checks. Set paths and devices explicitly before using a launcher. Full clean-environment training and robot validation are separate from source and unit tests.

Model weights, datasets, environments, and binary SDKs are distributed separately. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for component licenses.

## License

Project-owned additions use [Apache-2.0](LICENSE). Bundled upstream components retain their respective licenses.
