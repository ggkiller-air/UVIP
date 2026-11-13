# Headless RTX deployment fixes and validation

The LIBERO tactile runner was validated on two RTX 3090 GPUs, one for the full
JAX Teacher policy and one for Isaac simulation, communicating over localhost.
The simulation and policy use separate Python environments. No H200 is needed
for this configuration.

## Fixes included in Tabero

- Bind both `contact_gripper` and object-filtered `contact_grasp_<object>` sensors
  to `gelsight_mini_case_.*` for the `physx_rigid_gelpads` robot asset. In the
  tested stack, the finger bodies reported zero force during grasping while the
  minicase bodies reported contact. Validate the binding again when changing
  the robot asset or simulation version.
- Provide the missing base-relative TCP pose and signed two-joint gripper
  observation functions used by the published state interface. The TCP pose is
  xyz plus a wxyz quaternion; the gripper observation is `[q_left, -q_right]`.
- Support a LIBERO-only import mode to avoid importing unused UR10e, factory,
  articulated tasks and the native Isaac Lab task registry on older Lab versions.
- Record the executed action, raw left/right forces, inference latency and
  environment-step latency in step traces, and wall time in episode metrics.
- Allow FFmpeg and the five-panel exporter's FFprobe executable outside
  `/usr/bin/ffmpeg` and `/usr/bin/ffprobe`.
- Provide an opt-in standalone-process exit after the rollout function returns
  and artifact writers finish. This avoids the observed Replicator shutdown
  hang. It skips normal Kit teardown and is intended for standalone evaluation
  subprocesses; leave it disabled when normal cleanup is required.

Existing success predicates, eight-step success confirmation, the 13D
ForcePositionAction algorithm and its `squeeze_ff_k_load_z=0.9` setting are
unchanged by these fixes.

## Runtime switches

Set these in the simulation environment before launching evaluation:

```bash
export TABERO_LIBERO_ONLY=1
export TABERO_FFMPEG="$(command -v ffmpeg)"
export TABERO_FFPROBE="$(command -v ffprobe)"
# Optional workaround for a confirmed Kit/Replicator teardown hang:
export TABERO_FAST_EXIT=1
```

`TABERO_LIBERO_ONLY` and `TABERO_FAST_EXIT` are disabled unless set to `1`.
The FFmpeg and FFprobe defaults remain `/usr/bin/ffmpeg` and `/usr/bin/ffprobe`.
The minicase contact binding is
the tactile configuration default in this checkout; it is not controlled by
these switches.

Select an idle GPU independently for each process. Kit renderer enumeration and
CUDA-visible device enumeration can differ: verify both the renderer's active
GPU and the CUDA UUID rather than assuming their numeric indices match. Use
`--server-host 127.0.0.1` and the policy server's matching port on the client.
Disable Kit multi-GPU rendering when reserving one card for simulation.

## Companion compatibility patches

The validated simulation used Python 3.11.15, Isaac Sim 5.0.0.0, Isaac Lab v2.2.0
(`46dff135f44683f031edf346e544fcfd8456b2bb`), PyTorch 2.7.0+cu126 and matching
torch_scatter 2.1.2+pt27cu126. It required a small set of official Lab v2.3.0 APIs
from commit `3c6e67bb5c7ada942a6d1884ab69338f57596f77`:

- [Absolute binary action classes](deployment/patches/isaaclab_api_backport.patch).
  Parent configuration construction needs these classes; evaluation still uses
  the 13D ForcePositionAction.
- [Place MDP helpers](deployment/patches/isaaclab_place_backport.patch).

For a separate Isaac Lab checkout at the v2.2.0 commit above, check and apply
each patch from that checkout's root with `git apply --check <patch>` followed
by `git apply <patch>`. Use absolute patch paths or paths relative to the Lab
checkout. These patches are for the recorded v2.2.0 base; newer versions may
already contain the APIs.

The separate Tabero-VTLA checkout was at
`1ed9cf44c05bc63fa3b3dbc0ca83ce9dbc8b7b2e`. Its optional
[policy-server patch](deployment/patches/vtla_localhost_records.patch) binds
the server to `127.0.0.1` and allows `TABERO_POLICY_RECORD_DIR` to select a fresh
record directory when `--record` is enabled. Apply it from that checkout's root.
Policy inference used JAX/jaxlib 0.5.3, Flax 0.10.2 and Orbax 0.11.13.

The tested Teacher checkpoint is `NathanWu7/pi0_lora_tacfield_tabero`, revision
`1ce3438ce5f290da65aff286935ecf97e9ea4046`, step 49999. Keep its original
normalization statistics. If a config requests asset ID
`NathanWu7/tabero_object_25`, point that ID to the checkpoint's original `tabero`
statistics. Do not recompute statistics to work around a path mismatch.

Weights, datasets, local driver libraries, environment directories and rollout
artifacts are not included in the source commit. Download assets into separate
storage and use the matching user-space graphics libraries for the installed
driver. Hugging Face downloads in this deployment used
`HF_ENDPOINT=https://hf-mirror.com` and verified files against pinned revisions.

## Observed validation results

Sensor validation completed 100 neutral and 240 approach/grasp/release steps.
Both camera streams advanced; both camera and both tactile videos decoded all
340 frames. Neutral and final release forces were zero. Contact force and
marker displacement increased during grasping; all saved arrays were finite.

| task0/demo0 instruction | Result | Steps / inference chunks | Mean measured grip force |
|---|---|---:|---:|
| firmly | success | 146 / 15 | 48.65 N |
| gently | success | 140 / 14 | 6.19 N |

The force column uses the runner's full-episode smoothed
`abs(fL_z) + abs(fR_z)` metric. Video frame counts matched step traces; executed
actions were finite and 13D. One-second NVML sampling observed peaks of
8493 MiB for policy inference and 5542 MiB for a single simulation process.
Single-GPU co-residency was not tested.

These are two functional samples with the minicase/k=0.9 profile on the
compatibility stack above, not a full benchmark or a reproduction of the
paper's finger/k=0.6 protocol. In the firm grasp-valid segment, 85/86 steps
reached the closed command limit; mean model, feed-forward target and raw
measured squeeze were 89.51 N, 170.07 N and 79.95 N respectively. Investigate
that saturation before claiming accurate force tracking.

Headless startup retained
`GLInteropContext::init: carb::windowing is not available` with GLFW/default
display warnings. Actual Vulkan rendering and the two rollouts completed; the
logs are not error-free. No OOM, CUDA illegal access, rendering crash or
non-finite observations occurred in the accepted runs.

Focused CPU regression checks passed (63 tests). With the FFmpeg/FFprobe
environment variables above set to installed executables, run:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_episode_video.py \
  tests/test_online_tactile_buffer.py \
  tests/test_episode_metrics.py \
  tests/test_run_task_evaluations.py \
  tests/test_export_mode6_five_panel_video.py
```
