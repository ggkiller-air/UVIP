# Data Collection and Deployment

PICO teleoperation provides motion input to SONIC whole-body control. Camera and tactile publishers send observations over ZMQ; the exporter aligns them with robot state and control targets.

## Entry points

Paths below are relative to `collection/`.

| Function | Source |
|---|---|
| Collection launcher | `gear_sonic/scripts/launch_data_collection.py` |
| Trajectory exporter | `gear_sonic/scripts/run_data_exporter.py` |
| PICO input | `gear_sonic/scripts/pico_manager_thread_server.py` |
| Camera viewer | `gear_sonic/scripts/run_camera_viewer.py` |
| Tactile subscriber | `gear_sonic/utils/inference/tactile_subscriber.py` |
| Tactile serial interface | `JuQiao/` |
| Policy inference | `gear_sonic/scripts/run_vla_inference.py`, `gear_sonic/scripts/launch_inference.py` |
| Robot control | `decoupled_wbc/`, `gear_sonic_deploy/` |

## Setup

Dependencies are declared in `gear_sonic/pyproject.toml`, `decoupled_wbc/pyproject.toml`, and `JuQiao/requirements.txt`. Review `install_scripts/` for system dependencies.

Obtain SONIC weights, robot meshes, PICO services, and C++ SDK dependencies separately. Configure camera and serial devices, network interfaces, ZMQ endpoints, and environment paths before using `reference_launchers/`.

Launchers resolve `collection/` relative to the release repository. Set `UNIVLAT_COLLECTION_ROOT` to override that location; the onboard services launcher uses `G1_WBC_ROOT`. The collection and teleoperation environments remain separate: `.venv_data_collection` and `.venv_teleop` inside that directory.

For data collection, set `TASK_PROMPT` explicitly. The default robot IP is `192.168.123.164`, configurable with `G1_IP`. Camera and tactile ports default to `5555` and `5558`. Review these values before launching:

```bash
export TASK_PROMPT="Hold the basket steady while the person loads objects into it."
bash reference_launchers/start_data_collection.sh
```

The external PICO video sender requires `PICO_VIDEO_ROOT`. Isaac Sim visualizers require `ISAAC_SIM_ROOT` (cloth/merged replay) or `ISAAC_ROOT` (tactile replay). These assets are not installed automatically.

Validate observation streams and the emergency-stop procedure before enabling robot motion. This platform has no physical hands; hand fields retained by the interface are placeholders.

See [Data Format](DATA_FORMAT.md) for recorded fields. Timestamp alignment and resampling are implemented in the exporter.
