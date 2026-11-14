"""
VLA inference runner — NO ROS 2 DEPENDENCY.

Runs an Isaac-GR00T VLA policy against the Sonic whole-body control stack.
All communication uses ZMQ:
  1. Robot state  -> ZMQ SUB on ``g1_debug`` topic (from C++ zmq_output_handler)
  2. Actions out  -> ZMQ PUB (latent protocol v4: motion token + hand joints)
  3. Camera       -> ZMQ/TCP via ComposedCameraClientSensor
  4. Keyboard     -> ZMQ SUB via ZMQKeyboardSubscriber

Uses the Isaac-GR00T PolicyClient (ZMQ REQ/REP) to communicate with a
running PolicyServer.

Keyboard commands (received via ZMQ from the standalone keyboard publisher):
  p  -> pause / resume the policy loop
  k  -> start / stop the C++ control loop
  i  -> send initial pose and switch to POSE mode
  t  -> change prompt at runtime (publisher sends ``prompt:<text>``)
  m  -> mark a human-contact stage in the deployment trace
  [  -> toggle left hand open/closed for initial pose
  ]  -> toggle right hand open/closed for initial pose
  c  -> start recording (handled by data exporter if running)
  s  -> stop recording success (handled by data exporter)
  f  -> stop recording failure (handled by data exporter)
  q  -> gracefully stop inference and finalize the deployment trace
"""

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time

import numpy as np
import tyro
import zmq

from gear_sonic.camera.composed_camera import ComposedCameraClientSensor
from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
from gear_sonic.utils.data_collection.keyboard_subscriber import (
    DEFAULT_ZMQ_KEYBOARD_PORT,
    ZMQKeyboardSubscriber,
)
from gear_sonic.utils.data_collection.telemetry import Telemetry
from gear_sonic.utils.data_collection.transforms import compute_projected_gravity
from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber
from gear_sonic.utils.inference.dataset_initial_poses import (
    DatasetInitialPoses,
    load_dataset_initial_poses,
)
from gear_sonic.utils.inference.deployment_trace import (
    DeploymentTraceRecorder,
    snapshot_tree,
)
from gear_sonic.utils.inference.initial_poses import LATENT_INITIAL_MOTION_TOKEN
from gear_sonic.utils.inference.tactile_subscriber import TACTILE_DEVICES, TactileSubscriber
from gear_sonic.utils.inference.vla_utils import (
    blend_action_frame,
    calculate_latency_compensated_index,
    concat_action,
    prepare_observation_for_eval,
    should_trigger_new_inference,
)
from gear_sonic.utils.teleop.solver.hand.g1_gripper_ik_solver import (
    G1GripperInverseKinematicsSolver,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
    build_command_message,
    build_planner_message,
    pack_pose_message,
)


@dataclass
class InferenceConfig:
    """CLI config for the VLA inference runner."""

    # Policy server (Isaac-GR00T PolicyServer)
    host: str = "localhost"
    """The host address of the Isaac-GR00T PolicyServer."""

    port: int = 5550
    """The port of the Isaac-GR00T PolicyServer."""

    policy_timeout_ms: int = 60_000
    """Timeout for one policy request, including a slow first inference."""

    # Control
    action_publish_rate: int = 50
    """Rate at which individual actions are published to the C++ control loop (Hz)."""

    action_horizon: int = 40
    """Action horizon of the VLA policy (number of future actions per inference)."""

    rate: float = 1 / 0.4
    """Rate at which we run the forward pass of the VLA policy (Hz)."""

    # Camera
    camera_host: str = "localhost"
    """Camera server host."""

    camera_port: int = 5555
    """Camera server port."""

    # ZMQ: Robot state (from C++ zmq_output_handler, g1_debug topic)
    state_zmq_host: str = "localhost"
    """ZMQ host for robot state (g1_debug topic from C++ deploy)."""

    state_zmq_port: int = 5557
    """ZMQ port for robot state (same socket as robot_config topic)."""

    # ZMQ: Action output (latent actions to C++ control loop)
    action_zmq_host: str = "localhost"
    """ZMQ host for action output (PUB socket)."""

    action_zmq_port: int = 5556
    """ZMQ port for action output."""

    # ZMQ: Keyboard input
    keyboard_zmq_host: str = "localhost"
    """ZMQ host for keyboard input."""

    keyboard_zmq_port: int = DEFAULT_ZMQ_KEYBOARD_PORT
    """ZMQ port for keyboard input."""

    # Camera modality
    stereo_ego_view: bool = True
    """Feed the ego view to the policy as a stereo pair (``ego_view_left`` +
    ``ego_view_right``) instead of a single monocular ``ego_view``. Must match
    the modality the policy was trained with. Requires the camera server to be
    started with ``--ego-view-camera usb_stereo`` (which publishes both
    ``ego_view_left`` and ``ego_view_right`` image keys)."""

    use_tactile: bool = True
    """Require and forward current vest/left-arm/right-arm tactile frames."""

    zero_tactile_observation: bool = False
    """Provide synthetic all-zero vest/left-arm/right-arm frames without
    subscribing to the tactile publisher. Only for zero-tactile ablations."""

    tactile_zmq_host: str = "localhost"
    """Host for the JuQiao tactile publisher."""

    tactile_zmq_port: int = 5558
    """Port for the JuQiao tactile publisher."""

    tactile_max_age_sec: float = 0.1
    """Maximum accepted age for each tactile device frame."""

    tactile_ema_tau_sec: float = 0.0
    """EMA time constant applied to every queued tactile source sample. Zero disables it."""

    tactile_history_length: int = 1
    """Number of source-time tactile frames sent to the policy per request."""

    tactile_history_period_sec: float = 0.02
    """Spacing between tactile history frames; 0.02 matches the 50 Hz training data."""

    action_chunk_blend_frames: int = 0
    """Number of 50 Hz frames used to blend from the previous action chunk."""

    # Embodiment
    embodiment_tag: str = "unitree_g1_sonic"
    """Embodiment tag for policy inference."""

    # Prompt / eval
    prompt: str = "demo"
    """The language prompt for the VLA policy."""

    # Initial pose
    dataset_path: str = ""
    """Optional LeRobot dataset path. When set, the initial motion token sent
    on 'i' is the per-prompt mean of first-frame ``action.motion_token`` values
    from that dataset (falling back to a global mean over all episodes, and to
    the hardcoded LATENT_INITIAL_MOTION_TOKEN if the dataset can't be loaded)."""

    initial_pose_ramp_seconds: float = 1.0
    """Duration over which to cosine-ease the motion token (and hand joints)
    from the last sent value to the initial-pose target when 'i' is pressed.
    Set to 0 to disable smoothing and snap directly to the target (legacy
    behavior). Ignored on the first 'i' press of a session (no last-sent
    value to ramp from)."""

    practice_mode: bool = False
    """Run policy inference but never publish policy actions to the robot.
    The ``i`` initial-pose command remains available, and ``p`` can be used to
    practise pause/resume without releasing GR00T actions."""

    deployment_trace_dir: str = ""
    """Exact output directory for a lossless deployment trace. Empty disables
    tracing. The directory must not already exist."""

    deployment_trace_label: str = ""
    """Human-readable method/run label stored in the trace manifest."""

    deployment_checkpoint: str = ""
    """Checkpoint path stored as provenance in the trace manifest."""

    # Debug
    verbose_timing: bool = False
    """Whether to always print timing info (not just when loop is slow)."""


def print_green(x):
    print(f"\033[92m{x}\033[0m")


# ---------------------------------------------------------------------------
# Action packing (latent protocol v4)
# ---------------------------------------------------------------------------


def pack_latent_action_message(
    motion_token: np.ndarray,
    frame_index: np.ndarray,
    left_hand_joints: np.ndarray = None,
    right_hand_joints: np.ndarray = None,
) -> bytes:
    """Pack a single motion-token action into a ZMQ message (Protocol v4).

    Args:
        motion_token: Shape ``[64]`` (flat) or ``[1, 64]``.
        frame_index:  Shape ``[1]``.
        left_hand_joints:  Shape ``[7]`` or ``[1, 7]``, optional.
        right_hand_joints: Shape ``[7]`` or ``[1, 7]``, optional.

    Returns:
        Packed ZMQ message bytes.
    """
    motion_token = np.asarray(motion_token, dtype=np.float32)
    frame_index = np.asarray(frame_index, dtype=np.int64)

    if frame_index.ndim == 0:
        frame_index = np.array([frame_index], dtype=np.int64)
    elif frame_index.shape[0] != 1:
        frame_index = frame_index[:1]

    if motion_token.ndim == 1:
        motion_token = motion_token.reshape(1, -1)

    pose_data = {
        "token_state": motion_token,
        "frame_index": frame_index,
    }

    if left_hand_joints is not None:
        left_hand_joints = np.asarray(left_hand_joints, dtype=np.float32)
        if left_hand_joints.ndim == 1:
            if left_hand_joints.shape[0] != 7:
                raise ValueError(
                    f"left_hand_joints must have shape [7], got {left_hand_joints.shape}"
                )
            left_hand_joints = left_hand_joints.reshape(1, 7)
        pose_data["left_hand_joints"] = left_hand_joints

    if right_hand_joints is not None:
        right_hand_joints = np.asarray(right_hand_joints, dtype=np.float32)
        if right_hand_joints.ndim == 1:
            if right_hand_joints.shape[0] != 7:
                raise ValueError(
                    f"right_hand_joints must have shape [7], got {right_hand_joints.shape}"
                )
            right_hand_joints = right_hand_joints.reshape(1, 7)
        pose_data["right_hand_joints"] = right_hand_joints

    return pack_pose_message(pose_data, topic="pose", version=4)


def get_action_field(action_dict: dict, key: str):
    """Get action field from dict, checking both with and without 'action.' prefix."""
    value = action_dict.get(key)
    if value is not None:
        return value
    value = action_dict.get(f"action.{key}")
    if value is not None:
        return value
    raise AssertionError(
        f"Required action field '{key}' (or 'action.{key}') not found in processed_action. "
        f"Available keys: {list(action_dict.keys())}"
    )


def get_action_frame(action_dict: dict, key: str, index: int) -> np.ndarray:
    """Return one time step from a model action field."""
    value = np.asarray(get_action_field(action_dict, key), dtype=np.float32)
    if value.ndim == 3:
        value = value[0]
    if value.ndim == 2:
        value = value[min(index, value.shape[0] - 1)]
    return value


# ---------------------------------------------------------------------------
# Observation / inference helpers
# ---------------------------------------------------------------------------


def prepare_observation_from_sensors(
    camera_subscriber,
    state_subscriber,
    robot_model,
    language_prompt: str,
    log_errors: bool = False,
    stereo_ego_view: bool = True,
    tactile_subscriber=None,
    use_tactile: bool = True,
    zero_tactile_observation: bool = False,
    tactile_history_length: int = 1,
    tactile_history_period_sec: float = 0.02,
):
    """Read sensors and prepare observation for the VLA policy.

    Returns:
        observation dict, or None if sensor data not yet available.
    """
    camera_msg = camera_subscriber.read()
    if camera_msg is None:
        if log_errors:
            print("[DEBUG] prepare_observation: waiting for camera msg..", flush=True)
        return None

    state_msg = state_subscriber.get_msg()
    if state_msg is None:
        if log_errors:
            print("[DEBUG] prepare_observation: waiting for state msg..", flush=True)
        return None

    if use_tactile and zero_tactile_observation:
        raise ValueError("live tactile and synthetic zero tactile are mutually exclusive")

    tactile = None
    if use_tactile:
        if tactile_subscriber is None:
            raise ValueError("use_tactile=True requires a tactile_subscriber")
        if tactile_history_length > 1:
            tactile = tactile_subscriber.read_history(
                tactile_history_length, tactile_history_period_sec
            )
        else:
            tactile = tactile_subscriber.read()
        if tactile is None:
            if log_errors:
                print(
                    f"[DEBUG] prepare_observation: {tactile_subscriber.status()}",
                    flush=True,
                )
            return None
    elif zero_tactile_observation:
        tactile = {
            device: np.zeros((tactile_history_length, 256), dtype=np.uint8)
            for device in TACTILE_DEVICES
        }

    # Copy index finger data to middle finger (hardware coupling)
    state_msg["left_hand_q"][5] = state_msg["left_hand_q"][3]
    state_msg["left_hand_q"][6] = state_msg["left_hand_q"][4]

    qpos = robot_model.get_configuration_from_actuated_joints(
        body_actuated_joint_values=state_msg["body_q"],
        left_hand_actuated_joint_values=state_msg["left_hand_q"],
        right_hand_actuated_joint_values=state_msg["right_hand_q"],
    )

    images = camera_msg["images"]
    video = {}
    if stereo_ego_view:
        for eye_key in ("ego_view_left", "ego_view_right"):
            if eye_key not in images:
                if log_errors:
                    print(
                        f"[DEBUG] prepare_observation: stereo_ego_view set but "
                        f"'{eye_key}' missing from camera images "
                        f"(available: {list(images.keys())}). Is the camera server "
                        f"running with --ego-view-camera usb_stereo?",
                        flush=True,
                    )
                return None
            video[eye_key] = images[eye_key][np.newaxis, np.newaxis]
        ego_timestamp = camera_msg["timestamps"]["ego_view_left"]
    else:
        video["ego_view"] = images["ego_view"][np.newaxis, np.newaxis]
        ego_timestamp = camera_msg["timestamps"]["ego_view"]

    if "left_wrist" in images:
        video["left_wrist"] = images["left_wrist"][np.newaxis, np.newaxis]
    if "right_wrist" in images:
        video["wrist_view"] = images["right_wrist"][np.newaxis, np.newaxis]

    observation = {
        "video": video,
        "state": {},
        "language": {
            "annotation.human.task_description": [[language_prompt]],
        },
        "q": np.asarray(qpos, dtype=np.float32)[np.newaxis, np.newaxis],
        "timestamps": ego_timestamp,
    }
    if tactile is not None:
        observation["tactile"] = {}
        for key, value in tactile.items():
            array = np.asarray(value, dtype=np.uint8)
            if array.ndim == 1:
                array = array[np.newaxis, :]
            if array.ndim != 2 or array.shape[1] != 256:
                raise ValueError(f"invalid tactile history shape for {key}: {array.shape}")
            observation["tactile"][key] = array[np.newaxis, ...]

    observation = prepare_observation_for_eval(robot_model, observation)

    # Projected gravity for Sonic latent embodiment
    assert "base_quat" in state_msg, "base_quat not found in state_msg"
    base_quat = np.asarray(state_msg["base_quat"], dtype=np.float64)
    assert base_quat.shape == (4,), "base_quat must have shape (4,)"
    projected_gravity = compute_projected_gravity(base_quat)
    observation["state"]["projected_gravity"] = np.asarray(
        projected_gravity, dtype=np.float32
    )[np.newaxis, np.newaxis]

    return observation


@dataclass
class PolicyInferenceResult:
    """Full PolicyServer response plus the action accepted by the control path."""

    raw_action: dict | None
    processed_action: dict | None
    info: object = None
    rejection_reason: str = ""


def run_policy_inference_detailed(policy, observation, robot_model) -> PolicyInferenceResult:
    """Run one request while retaining the complete response for tracing."""
    try:
        action, info = policy.get_action(observation)
        raw_action = {
            key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
            for key, value in action.items()
        }

        motion_key = "motion_token" if "motion_token" in action else "action.motion_token"
        if np.abs(action[motion_key]).max() > 1.25:
            reason = (
                f"action['{motion_key}'] max "
                f"({np.abs(action[motion_key]).max():.4f}) > 1.25"
            )
            print(
                f"[Warning] {reason}. Exceeds action bound, skipping."
            )
            return PolicyInferenceResult(
                raw_action=raw_action,
                processed_action=None,
                info=info,
                rejection_reason=reason,
            )

        action_for_control = dict(action)
        action_for_control.pop("task_progress", None)
        action_for_control.pop("action.task_progress", None)
        processed_action = concat_action(robot_model, action_for_control)
        return PolicyInferenceResult(
            raw_action=raw_action,
            processed_action=processed_action,
            info=info,
        )
    except Exception as e:
        print(f"Error in inference: {e}")
        import traceback

        traceback.print_exc()
        return PolicyInferenceResult(
            raw_action=None,
            processed_action=None,
            rejection_reason=f"{type(e).__name__}: {e}",
        )


def run_policy_inference_and_process(policy, observation, robot_model):
    """Compatibility wrapper returning only the control-path action."""
    return run_policy_inference_detailed(policy, observation, robot_model).processed_action


def _inference_worker_loop(
    inference_queue: queue.Queue,
    result_queue: queue.Queue,
    stop_event: threading.Event,
    busy_event: threading.Event,
    prepare_obs_fn,
    inference_fn,
    trace_recorder=None,
    trace_metadata_fn=None,
):
    """Persistent worker thread for async inference."""
    while not stop_event.is_set():
        try:
            try:
                request = inference_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            busy_event.set()
            try:
                observation = prepare_obs_fn()
                if observation is None:
                    print("[DEBUG] Worker thread: Observation is None, skipping", flush=True)
                    continue

                observation_arrays = observation_metadata = None
                if trace_recorder is not None:
                    observation_arrays, observation_metadata = snapshot_tree(
                        observation, prefix="observation"
                    )

                inference_start_time = time.monotonic()
                result = inference_fn(observation)
                inference_end_time = time.monotonic()
                if not isinstance(result, PolicyInferenceResult):
                    result = PolicyInferenceResult(None, result)

                if trace_recorder is not None:
                    sensor_trace = (
                        trace_metadata_fn() if trace_metadata_fn is not None else {}
                    )
                    trace_recorder.record_inference(
                        inference_id=request["inference_id"],
                        observation_arrays=observation_arrays,
                        observation_metadata=observation_metadata,
                        action=result.raw_action,
                        info=result.info,
                        metadata={
                            **request,
                            "inference_start_monotonic_ns": int(inference_start_time * 1e9),
                            "inference_end_monotonic_ns": int(inference_end_time * 1e9),
                            "inference_latency_sec": inference_end_time - inference_start_time,
                            "accepted_for_control": result.processed_action is not None,
                            "rejection_reason": result.rejection_reason,
                            "sensor_trace": sensor_trace,
                        },
                    )

                if result.processed_action is not None:
                    try:
                        result_queue.put_nowait(
                            (
                                request["inference_id"],
                                result.processed_action,
                                inference_start_time,
                            )
                        )
                    except queue.Full:
                        try:
                            result_queue.get_nowait()
                            result_queue.put_nowait(
                                (
                                    request["inference_id"],
                                    result.processed_action,
                                    inference_start_time,
                                )
                            )
                        except queue.Empty:
                            result_queue.put_nowait(
                                (
                                    request["inference_id"],
                                    result.processed_action,
                                    inference_start_time,
                                )
                            )
            finally:
                busy_event.clear()
        except Exception as e:
            print(f"Error in inference worker thread: {e}")
            import traceback

            traceback.print_exc()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _compute_closed_hand_joints(side: str) -> np.ndarray:
    """Compute closed hand joint positions using G1GripperInverseKinematicsSolver."""
    side_str = "left" if side.upper() == "L" else "right"
    solver = G1GripperInverseKinematicsSolver(side=side_str)
    return solver._get_middle_close_q_desired().astype(np.float32)


def main(config: InferenceConfig):
    if config.use_tactile and config.zero_tactile_observation:
        raise ValueError("live tactile and synthetic zero tactile are mutually exclusive")
    if config.tactile_ema_tau_sec < 0:
        raise ValueError("tactile_ema_tau_sec must be non-negative")
    if config.tactile_history_length <= 0:
        raise ValueError("tactile_history_length must be positive")
    if config.tactile_history_period_sec <= 0:
        raise ValueError("tactile_history_period_sec must be positive")
    if config.action_chunk_blend_frames < 0:
        raise ValueError("action_chunk_blend_frames must be non-negative")

    pause_loop = True
    shutdown_requested = False

    robot_model = instantiate_g1_robot_model(waist_location="lower_and_upper_body")

    # Isaac-GR00T PolicyClient
    from gr00t.policy.server_client import PolicyClient

    n1_policy = PolicyClient(
        host=config.host,
        port=config.port,
        timeout_ms=config.policy_timeout_ms,
    )

    print(f"Connecting to PolicyServer at {config.host}:{config.port}...")
    if n1_policy.ping():
        print_green("PolicyServer is reachable.")
    else:
        print("WARNING: PolicyServer not reachable. Inference will fail until server is up.")

    deployment_metadata = n1_policy.get_deployment_metadata()
    if deployment_metadata:
        expected_video_keys = ["ego_view_left", "ego_view_right"] if config.stereo_ego_view else ["ego_view"]
        checks = {
            "video_keys": expected_video_keys,
            "requires_tactile": config.use_tactile or config.zero_tactile_observation,
            "action_horizon": config.action_horizon,
        }
        mismatches = [
            f"{key}={deployment_metadata.get(key)!r} (client expects {expected!r})"
            for key, expected in checks.items()
            if deployment_metadata.get(key) != expected
        ]
        if mismatches:
            raise ValueError("Policy deployment contract mismatch: " + "; ".join(mismatches))
        print_green(f"Policy deployment contract verified: {deployment_metadata}")

    state_subscriber = ZMQStateSubscriber(
        host=config.state_zmq_host,
        port=config.state_zmq_port,
    )

    camera_subscriber = ComposedCameraClientSensor(
        server_ip=config.camera_host, port=config.camera_port
    )

    tactile_subscriber = None
    if config.use_tactile:
        tactile_subscriber = TactileSubscriber(
            host=config.tactile_zmq_host,
            port=config.tactile_zmq_port,
            max_age_sec=config.tactile_max_age_sec,
            ema_tau_sec=config.tactile_ema_tau_sec,
        )
        print_green(
            f"Tactile subscriber connected to tcp://{config.tactile_zmq_host}:"
            f"{config.tactile_zmq_port} (max age {config.tactile_max_age_sec:.3f}s, "
            f"EMA tau {config.tactile_ema_tau_sec:.3f}s, history "
            f"{config.tactile_history_length}x{config.tactile_history_period_sec:.3f}s)"
        )

    zmq_context = zmq.Context()
    zmq_socket = zmq_context.socket(zmq.PUB)
    zmq_socket.bind(f"tcp://{config.action_zmq_host}:{config.action_zmq_port}")
    time.sleep(0.1)
    print_green(
        f"ZMQ action socket bound to tcp://{config.action_zmq_host}:{config.action_zmq_port}"
    )
    print_green(f"Using embodiment tag: {config.embodiment_tag}")

    keyboard_listener = ZMQKeyboardSubscriber(
        port=config.keyboard_zmq_port, host=config.keyboard_zmq_host
    )

    trace_recorder: DeploymentTraceRecorder | None = None
    trace_state_subscriber: ZMQStateSubscriber | None = None
    if config.deployment_trace_dir:
        trace_manifest = {
            "label": config.deployment_trace_label,
            "checkpoint": str(Path(config.deployment_checkpoint).expanduser().absolute())
            if config.deployment_checkpoint
            else "",
            "dataset_path": str(Path(config.dataset_path).expanduser().absolute())
            if config.dataset_path
            else "",
            "prompt": config.prompt,
            "policy_host": config.host,
            "policy_port": config.port,
            "embodiment_tag": config.embodiment_tag,
            "action_publish_rate": config.action_publish_rate,
            "action_horizon": config.action_horizon,
            "stereo_ego_view": config.stereo_ego_view,
            "use_tactile": config.use_tactile,
            "zero_tactile_observation": config.zero_tactile_observation,
            "tactile_ema_tau_sec": config.tactile_ema_tau_sec,
            "tactile_history_length": config.tactile_history_length,
            "tactile_history_period_sec": config.tactile_history_period_sec,
            "action_chunk_blend_frames": config.action_chunk_blend_frames,
            "practice_mode": config.practice_mode,
            "deployment_metadata": deployment_metadata,
        }
        trace_recorder = DeploymentTraceRecorder(
            config.deployment_trace_dir,
            manifest=trace_manifest,
        )
        # A dedicated subscriber prevents 50 Hz trace feedback reads from
        # consuming messages needed by the inference observation subscriber.
        trace_state_subscriber = ZMQStateSubscriber(
            host=config.state_zmq_host,
            port=config.state_zmq_port,
        )
        print_green(f"Deployment trace recording: {trace_recorder.run_dir}")

    telemetry = Telemetry(window_size=100)

    loop_rate = config.action_publish_rate
    loop_period = 1.0 / loop_rate

    def current_trace_feedback() -> dict:
        if trace_state_subscriber is None:
            return {}
        state = trace_state_subscriber.get_msg(clear=False)
        if state is None:
            return {}
        try:
            def assemble_qpos(body_key: str, left_key: str, right_key: str) -> np.ndarray:
                body = np.asarray(state[body_key], dtype=np.float32).copy()
                left = np.asarray(state[left_key], dtype=np.float32).copy()
                right = np.asarray(state[right_key], dtype=np.float32).copy()
                left[5] = left[3]
                left[6] = left[4]
                return np.asarray(
                    robot_model.get_configuration_from_actuated_joints(
                        body_actuated_joint_values=body,
                        left_hand_actuated_joint_values=left,
                        right_hand_actuated_joint_values=right,
                    ),
                    dtype=np.float32,
                )

            qpos = assemble_qpos("body_q", "left_hand_q", "right_hand_q")
            wbc_action = assemble_qpos(
                "last_action", "last_left_hand_action", "last_right_hand_action"
            )
            # C++ exposes the decoded SONIC motion target for the body. Hand
            # targets remain the most recent hand action on the same tick.
            qpos_target = assemble_qpos(
                "body_q_target", "last_left_hand_action", "last_right_hand_action"
            )
            return {
                "qpos": qpos,
                "qpos_target": qpos_target,
                "wbc_action": wbc_action,
                "body_dq": np.asarray(state["body_dq"], dtype=np.float32).copy(),
                "qpos_state_timestamp": float(
                    state.get("ros_timestamp", state.get("timestamp", float("nan")))
                ),
                "feedback_index": int(state.get("index", -1)),
                "feedback_sample_monotonic_ns": time.monotonic_ns(),
            }
        except (KeyError, IndexError, TypeError, ValueError):
            return {}

    def record_published_pose_action(
        *,
        protocol_frame_index: int,
        inference_id: int,
        chunk_index: int,
        source: str,
        motion_token: np.ndarray,
        left_hand_joints: np.ndarray,
        right_hand_joints: np.ndarray,
    ) -> None:
        if trace_recorder is None:
            return
        feedback = current_trace_feedback()
        trace_recorder.record_executed_action(
            protocol_frame_index=protocol_frame_index,
            inference_id=inference_id,
            chunk_index=chunk_index,
            source=source,
            motion_token=motion_token,
            left_hand_joints=left_hand_joints,
            right_hand_joints=right_hand_joints,
            qpos=feedback.get("qpos"),
            qpos_target=feedback.get("qpos_target"),
            wbc_action=feedback.get("wbc_action"),
            body_dq=feedback.get("body_dq"),
            qpos_state_timestamp=feedback.get("qpos_state_timestamp", float("nan")),
            feedback_index=feedback.get("feedback_index", -1),
            feedback_sample_monotonic_ns=feedback.get(
                "feedback_sample_monotonic_ns", -1
            ),
        )

    # Track C++ control loop state
    cpp_loop_running = False
    cpp_mode = "OFF"  # "OFF", "PLANNER", or "POSE"

    # Track initial pose hand states
    initial_pose_left_hand_closed = False
    initial_pose_right_hand_closed = False

    # Last action we put on the wire — used by publish_initial_pose to ramp
    # from the robot's current commanded pose to the initial-pose target on
    # 'i', avoiding a one-frame snap. Remains None until the main loop has
    # sent at least one frame.
    last_sent_motion_token: np.ndarray | None = None
    last_sent_left_hand_joints: np.ndarray | None = None
    last_sent_right_hand_joints: np.ndarray | None = None

    # Optional dataset-derived initial poses (per-prompt average of first-frame
    # motion tokens). Falls back to LATENT_INITIAL_MOTION_TOKEN if not provided
    # or if loading fails.
    dataset_poses: DatasetInitialPoses | None = None
    if config.dataset_path:
        try:
            dataset_poses = load_dataset_initial_poses(config.dataset_path)
            print_green(
                f"Loaded dataset initial poses from {config.dataset_path} "
                f"({dataset_poses.n_episodes_loaded} episodes, "
                f"{len(dataset_poses.by_prompt)} tasks)"
            )
            print(dataset_poses.summary())
        except Exception as e:
            print(
                f"WARNING: failed to load dataset initial poses from "
                f"{config.dataset_path}: {e}. Falling back to hardcoded "
                f"LATENT_INITIAL_MOTION_TOKEN."
            )
            dataset_poses = None

    def publish_initial_pose():
        """Publish initial pose command to move robot to starting position.

        If a previous action frame has been sent and ``initial_pose_ramp_seconds
        > 0``, cosine-ease the motion token (and hand joints) from the last
        sent value to the target over that many seconds, one ZMQ frame per
        ``loop_period``. Otherwise snap directly to the target in a single
        frame (legacy behavior, used on the very first 'i' press).
        """
        nonlocal last_sent_motion_token
        nonlocal last_sent_left_hand_joints
        nonlocal last_sent_right_hand_joints

        print("Moving to initial pose")
        target_left_hand = (
            _compute_closed_hand_joints("L")
            if initial_pose_left_hand_closed
            else np.zeros(7, dtype=np.float32)
        )
        target_right_hand = (
            _compute_closed_hand_joints("R")
            if initial_pose_right_hand_closed
            else np.zeros(7, dtype=np.float32)
        )

        target_motion_token = np.asarray(LATENT_INITIAL_MOTION_TOKEN, dtype=np.float32)
        token_source = "hardcoded LATENT_INITIAL_MOTION_TOKEN"
        if dataset_poses is not None:
            current_prompt = language_prompt_ref[0]
            dataset_token = dataset_poses.lookup(current_prompt)
            if dataset_token is not None:
                target_motion_token = np.asarray(dataset_token, dtype=np.float32)
                if current_prompt in dataset_poses.by_prompt:
                    token_source = f"dataset mean for prompt {current_prompt!r}"
                else:
                    token_source = f"dataset global mean (prompt {current_prompt!r} not in dataset)"

        ramp_seconds = float(config.initial_pose_ramp_seconds)
        can_ramp = ramp_seconds > 0.0 and last_sent_motion_token is not None
        if can_ramp:
            n_steps = max(1, int(round(ramp_seconds * config.action_publish_rate)))
            start_token = np.asarray(last_sent_motion_token, dtype=np.float32)
            start_left = np.asarray(
                (
                    last_sent_left_hand_joints
                    if last_sent_left_hand_joints is not None
                    else target_left_hand
                ),
                dtype=np.float32,
            )
            start_right = np.asarray(
                (
                    last_sent_right_hand_joints
                    if last_sent_right_hand_joints is not None
                    else target_right_hand
                ),
                dtype=np.float32,
            )
            for i in range(1, n_steps + 1):
                # Cosine ease (smoothstep): zero velocity at both endpoints,
                # so the robot doesn't jerk into or out of the ramp.
                alpha = 0.5 - 0.5 * np.cos(np.pi * (i / n_steps))
                blended_token = ((1.0 - alpha) * start_token + alpha * target_motion_token).astype(
                    np.float32
                )
                blended_left = ((1.0 - alpha) * start_left + alpha * target_left_hand).astype(
                    np.float32
                )
                blended_right = ((1.0 - alpha) * start_right + alpha * target_right_hand).astype(
                    np.float32
                )
                ramp_msg = pack_latent_action_message(
                    motion_token=blended_token,
                    frame_index=np.array([0], dtype=np.int64),
                    left_hand_joints=blended_left,
                    right_hand_joints=blended_right,
                )
                zmq_socket.send(ramp_msg)
                record_published_pose_action(
                    protocol_frame_index=0,
                    inference_id=-1,
                    chunk_index=i - 1,
                    source="initial_pose_ramp",
                    motion_token=blended_token,
                    left_hand_joints=blended_left,
                    right_hand_joints=blended_right,
                )
                time.sleep(loop_period)
            print_green(
                f"Sent ramped latent initial pose via ZMQ "
                f"({n_steps} steps over {ramp_seconds:.2f}s, target: {token_source})"
            )
        else:
            zmq_message = pack_latent_action_message(
                motion_token=target_motion_token,
                frame_index=np.array([0], dtype=np.int64),
                left_hand_joints=target_left_hand,
                right_hand_joints=target_right_hand,
            )
            zmq_socket.send(zmq_message)
            record_published_pose_action(
                protocol_frame_index=0,
                inference_id=-1,
                chunk_index=0,
                source="initial_pose",
                motion_token=target_motion_token,
                left_hand_joints=target_left_hand,
                right_hand_joints=target_right_hand,
            )
            print_green(f"Sent latent initial pose via ZMQ ({token_source})")

        last_sent_motion_token = target_motion_token
        last_sent_left_hand_joints = target_left_hand
        last_sent_right_hand_joints = target_right_hand

        time.sleep(1.0)
        print("Initial pose done.")

    def send_cpp_control_command(start: bool, planner: bool = False):
        """Send C++ control loop start/stop commands via ZMQ."""
        nonlocal cpp_loop_running, cpp_mode
        try:
            cmd_msg = build_command_message(start=start, stop=not start, planner=planner)
            zmq_socket.send(cmd_msg)
            time.sleep(0.01)
            action_str = "start" if start else "stop"
            mode_str = "planner" if planner else "pose"
            cpp_loop_running = start
            if start:
                cpp_mode = "PLANNER" if planner else "POSE"
            else:
                cpp_mode = "OFF"
            print_green(f"Sent ZMQ command: {action_str} control loop ({mode_str} mode)")
            return True
        except Exception as e:
            action_str = "start" if start else "stop"
            print(f"Warning: Failed to send {action_str} command message: {e}")
            return False

    def run_practice_arm_demo():
        """Slowly bend and restore the left elbow while planner holds standing."""
        if not config.practice_mode:
            print("Arm demo is available only in --practice-mode")
            return
        if not cpp_loop_running or cpp_mode != "PLANNER":
            print("Arm demo requires PLANNER mode: press 'k' first, and run it before 'i'")
            return

        feedback = ZMQStateSubscriber(
            host=config.state_zmq_host,
            port=config.state_zmq_port,
        )
        try:
            deadline = time.monotonic() + 2.0
            state = None
            while state is None and time.monotonic() < deadline:
                state = feedback.get_msg()
                time.sleep(0.02)
        finally:
            feedback.close()

        if state is None:
            print("Arm demo cancelled: no fresh robot state")
            return

        body_q = np.asarray(state.get("body_q"), dtype=np.float32)
        temperatures = np.asarray(state.get("motor_temperature"), dtype=np.float32)
        if body_q.shape != (29,) or temperatures.shape != (58,):
            print("Arm demo cancelled: invalid joint or temperature feedback")
            return
        if float(np.max(temperatures)) >= 75.0:
            print(f"Arm demo cancelled: motor temperature is {float(np.max(temperatures)):.0f} C")
            return

        # Waist, then alternating left/right arm joints in the order expected
        # by ZMQManager. Index 9 is the left elbow.
        upper_indices = np.array(
            [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
        )
        baseline = body_q[upper_indices]
        elbow_index = 9
        amplitude = 0.2
        half_seconds = 2.0
        rate = 20
        steps = int(half_seconds * rate)

        print("Practice arm demo: slowly bending the left elbow and returning")
        for returning in (False, True):
            for step in range(steps + 1):
                phase = step / steps
                ease = 0.5 - 0.5 * np.cos(np.pi * phase)
                delta = amplitude * ((1.0 - ease) if returning else ease)
                velocity = amplitude * 0.5 * np.pi / half_seconds * np.sin(np.pi * phase)
                if returning:
                    velocity = -velocity

                target = baseline.copy()
                target[elbow_index] += delta
                target_velocity = np.zeros(17, dtype=np.float32)
                target_velocity[elbow_index] = velocity
                zmq_socket.send(
                    build_planner_message(
                        mode=0,
                        movement=(0.0, 0.0, 0.0),
                        facing=(1.0, 0.0, 0.0),
                        upper_body_position=target,
                        upper_body_velocity=target_velocity,
                    )
                )
                time.sleep(1.0 / rate)
        print_green("Practice arm demo complete; left elbow returned to its starting angle")

    # Async inference state
    cached_action_chunk = None
    cached_action_inference_id = -1
    action_chunk_index = 0
    blend_previous_chunk = None
    blend_previous_inference_id = -1
    blend_previous_index = 0
    blend_step = 0
    last_inference_time = 0.0
    inference_interval = 1.0 / config.rate
    inference_request_counter = 0

    zmq_frame_counter = 0

    PROMPT_MSG_PREFIX = "prompt:"
    STAGE_MSG_PREFIX = "stage:"

    def check_keyboard_input():
        nonlocal pause_loop, shutdown_requested, cpp_loop_running, cpp_mode
        nonlocal initial_pose_left_hand_closed, initial_pose_right_hand_closed
        nonlocal cached_action_chunk, cached_action_inference_id
        nonlocal action_chunk_index, last_inference_time
        nonlocal blend_previous_chunk, blend_previous_inference_id
        nonlocal blend_previous_index, blend_step
        nonlocal zmq_frame_counter

        key = keyboard_listener.read_msg()
        if key is None:
            return

        if trace_recorder is not None:
            trace_recorder.record_event(
                "keyboard",
                {
                    "key": key,
                    "policy_paused_before": pause_loop,
                    "cpp_loop_running_before": cpp_loop_running,
                    "cpp_mode_before": cpp_mode,
                    "prompt_before": language_prompt_ref[0],
                },
            )

        if key.startswith(PROMPT_MSG_PREFIX):
            new_prompt = key[len(PROMPT_MSG_PREFIX):]
            if new_prompt:
                old_prompt = language_prompt_ref[0]
                language_prompt_ref[0] = new_prompt
                print_green(f'Inference prompt changed: "{old_prompt}" -> "{new_prompt}"')
            else:
                print("Received empty prompt change -- ignoring.")
            return

        if key.startswith(STAGE_MSG_PREFIX):
            label = key[len(STAGE_MSG_PREFIX):].strip()
            if not label:
                print("Received empty stage marker -- ignoring.")
                return
            if trace_recorder is not None:
                trace_recorder.record_event("stage_marker", {"label": label})
                print_green(f"Trace stage marked: {label}")
            else:
                print("Stage marker ignored because deployment tracing is disabled")
            return

        if key == "c":
            print("Keyboard: 'c' (start recording -- handled by data exporter)")
        elif key == "s":
            print("Keyboard: 's' (stop recording success -- handled by data exporter)")
        elif key == "f":
            print("Keyboard: 'f' (stop recording failure -- handled by data exporter)")
        elif key == "q":
            pause_loop = True
            shutdown_requested = True
            print("Graceful inference shutdown requested; finalizing deployment trace")
        elif key == "i":
            print("Moving to initial pose")
            zmq_frame_counter = 0
            print("Reset ZMQ frame counter")
            if cpp_loop_running and cpp_mode == "PLANNER":
                if send_cpp_control_command(start=True, planner=False):
                    print("Switched to POSE mode (from PLANNER mode)")
                    # The C++ mode switch performs a safety reset that clears
                    # stale pose data. Publish only after that reset completes.
                    time.sleep(0.2)
                else:
                    print("Warning: Failed to switch to POSE mode")
                    return
            publish_initial_pose()
            cached_action_chunk = None
            cached_action_inference_id = -1
            action_chunk_index = 0
            blend_previous_chunk = None
            blend_previous_inference_id = -1
            blend_previous_index = 0
            blend_step = 0
            print("Cleared cached action chunk")
            if not cpp_loop_running:
                print("Note: C++ loop not running - press 'k' to start")
        elif key == "p":
            pause_loop = not pause_loop
            print(f"{'Paused' if pause_loop else 'Resumed'} policy loop")
            if config.practice_mode:
                print("PRACTICE MODE: GR00T actions remain blocked")
            if pause_loop:
                print("Policy loop paused (C++ loop still running - press 'k' to stop)")
            else:
                print("Policy loop resumed")
        elif key == "k":
            if cpp_loop_running:
                current_planner = cpp_mode == "PLANNER"
                print(f"Stopping C++ control loop (from {cpp_mode} mode)...")
                if send_cpp_control_command(start=False, planner=current_planner):
                    print("Stopped C++ control loop")
            else:
                print("Starting C++ control loop in PLANNER mode...")
                if send_cpp_control_command(start=True, planner=True):
                    print("Started C++ control loop in PLANNER mode")
                    print("Press 'i' to send initial pose and switch to POSE mode")
                    if pause_loop:
                        print("Note: Policy loop is paused - press 'p' to resume")
        elif key == "a":
            run_practice_arm_demo()
        elif key == "[":
            initial_pose_left_hand_closed = not initial_pose_left_hand_closed
            print(
                f"Initial pose left hand: {'closed' if initial_pose_left_hand_closed else 'open'}"
            )
        elif key == "]":
            initial_pose_right_hand_closed = not initial_pose_right_hand_closed
            print(
                f"Initial pose right hand: "
                f"{'closed' if initial_pose_right_hand_closed else 'open'}"
            )

    # Mutable prompt container (single-writer from keyboard, single-reader from inference)
    language_prompt_ref: list[str] = [config.prompt]
    print(f"Starting the policy loop with language prompt: {language_prompt_ref[0]}")
    if config.practice_mode:
        print_green("PRACTICE MODE: policy requests run, but GR00T actions are not published")

    inference_queue = queue.Queue(maxsize=1)
    result_queue = queue.Queue(maxsize=1)
    inference_stop_event = threading.Event()
    inference_busy_event = threading.Event()

    inference_worker_thread = threading.Thread(
        target=_inference_worker_loop,
        args=(
            inference_queue,
            result_queue,
            inference_stop_event,
            inference_busy_event,
            lambda: prepare_observation_from_sensors(
                camera_subscriber=camera_subscriber,
                state_subscriber=state_subscriber,
                robot_model=robot_model,
                language_prompt=language_prompt_ref[0],
                log_errors=True,
                stereo_ego_view=config.stereo_ego_view,
                tactile_subscriber=tactile_subscriber,
                use_tactile=config.use_tactile,
                zero_tactile_observation=config.zero_tactile_observation,
                tactile_history_length=config.tactile_history_length,
                tactile_history_period_sec=config.tactile_history_period_sec,
            ),
            lambda obs: run_policy_inference_detailed(
                policy=n1_policy, observation=obs, robot_model=robot_model
            ),
            trace_recorder,
            (
                lambda: (
                    {"tactile": tactile_subscriber.trace_metadata()}
                    if tactile_subscriber is not None
                    else (
                        {
                            "tactile": {
                                "source": "synthetic_zero",
                                "devices": list(TACTILE_DEVICES),
                            }
                        }
                        if config.zero_tactile_observation
                        else {}
                    )
                )
            ),
        ),
        daemon=True,
    )
    inference_worker_thread.start()

    try:
        while True:
            t_start = time.monotonic()
            check_keyboard_input()
            if shutdown_requested:
                break

            # Consume result first so last_inference_time is fresh before trigger check
            try:
                (
                    result_inference_id,
                    processed_action,
                    inference_start_time,
                ) = result_queue.get_nowait()
                inference_delay = time.monotonic() - inference_start_time
                next_action_chunk_index = calculate_latency_compensated_index(
                    inference_delay, config.action_publish_rate, config.action_horizon
                )
                if config.action_chunk_blend_frames > 0 and cached_action_chunk is not None:
                    blend_previous_chunk = cached_action_chunk
                    blend_previous_inference_id = cached_action_inference_id
                    blend_previous_index = action_chunk_index
                    blend_step = 0
                else:
                    blend_previous_chunk = None
                    blend_previous_inference_id = -1
                    blend_previous_index = 0
                    blend_step = 0
                action_chunk_index = next_action_chunk_index
                cached_action_chunk = processed_action
                cached_action_inference_id = result_inference_id
                last_inference_time = time.monotonic()
                if trace_recorder is not None:
                    trace_recorder.record_event(
                        "chunk_activated",
                        {
                            "inference_id": result_inference_id,
                            "result_consumption_delay_sec": inference_delay,
                            "starting_chunk_index": action_chunk_index,
                            "blend_frames": config.action_chunk_blend_frames,
                            "previous_inference_id": blend_previous_inference_id,
                            "previous_chunk_index": blend_previous_index,
                        },
                    )
                print_green(
                    f'New action chunk #{result_inference_id} '
                    f'(prompt: "{language_prompt_ref[0]}", '
                    f"latency: {inference_delay:.3f}s)"
                )
            except queue.Empty:
                pass

            worker_is_busy = inference_busy_event.is_set()
            should_start = should_trigger_new_inference(
                cached_chunk_exists=(cached_action_chunk is not None),
                inference_thread_running=worker_is_busy,
                time_since_last_inference=(time.monotonic() - last_inference_time),
                inference_interval=inference_interval,
            )

            if should_start:
                try:
                    inference_queue.put_nowait(
                        {
                            "inference_id": inference_request_counter,
                            "request_wall_time_ns": time.time_ns(),
                            "request_monotonic_time_ns": time.monotonic_ns(),
                            "prompt_at_trigger": language_prompt_ref[0],
                            "policy_paused_at_trigger": pause_loop,
                            "cpp_loop_running_at_trigger": cpp_loop_running,
                            "cpp_mode_at_trigger": cpp_mode,
                        }
                    )
                    inference_request_counter += 1
                except queue.Full:
                    pass

            if pause_loop:
                print("Pausing...", end="", flush=True)
                time.sleep(0.2)
                print(".", end="", flush=True)
                continue

            if config.practice_mode:
                _sleep_remaining(t_start, loop_period)
                continue

            with telemetry.timer("total_loop"):
                if cached_action_chunk is None:
                    print("[DEBUG] No cached chunk yet, waiting...", flush=True)
                    _sleep_remaining(t_start, loop_period)
                    continue

                processed_action = cached_action_chunk

                if processed_action is None or not processed_action:
                    print("[DEBUG] processed_action is None or empty, skipping", flush=True)
                else:
                    full_motion_token = np.asarray(
                        get_action_field(processed_action, "motion_token"), dtype=np.float32
                    )
                    if full_motion_token.ndim == 3:
                        full_motion_token = full_motion_token[0]
                    horizon = full_motion_token.shape[0] if full_motion_token.ndim == 2 else 1
                    current_idx = min(action_chunk_index, horizon - 1)
                    motion_token = get_action_frame(processed_action, "motion_token", current_idx)
                    left_hand_joints = get_action_frame(
                        processed_action, "left_hand_joints", current_idx
                    )
                    right_hand_joints = get_action_frame(
                        processed_action, "right_hand_joints", current_idx
                    )

                    source = "policy"
                    if (
                        blend_previous_chunk is not None
                        and blend_step < config.action_chunk_blend_frames
                    ):
                        motion_token = blend_action_frame(
                            get_action_frame(
                                blend_previous_chunk,
                                "motion_token",
                                blend_previous_index,
                            ),
                            motion_token,
                            blend_step,
                            config.action_chunk_blend_frames,
                        )
                        left_hand_joints = blend_action_frame(
                            get_action_frame(
                                blend_previous_chunk,
                                "left_hand_joints",
                                blend_previous_index,
                            ),
                            left_hand_joints,
                            blend_step,
                            config.action_chunk_blend_frames,
                        )
                        right_hand_joints = blend_action_frame(
                            get_action_frame(
                                blend_previous_chunk,
                                "right_hand_joints",
                                blend_previous_index,
                            ),
                            right_hand_joints,
                            blend_step,
                            config.action_chunk_blend_frames,
                        )
                        source = "policy_chunk_blend"
                        blend_previous_index = min(
                            blend_previous_index + 1, config.action_horizon - 1
                        )
                        blend_step += 1
                        if blend_step >= config.action_chunk_blend_frames:
                            blend_previous_chunk = None

                    frame_index = np.array([zmq_frame_counter], dtype=np.int64)
                    zmq_frame_counter += 1

                    zmq_message = pack_latent_action_message(
                        motion_token,
                        frame_index,
                        left_hand_joints=left_hand_joints,
                        right_hand_joints=right_hand_joints,
                    )
                    zmq_socket.send(zmq_message)
                    record_published_pose_action(
                        protocol_frame_index=int(frame_index[0]),
                        inference_id=cached_action_inference_id,
                        chunk_index=current_idx,
                        source=source,
                        motion_token=motion_token,
                        left_hand_joints=left_hand_joints,
                        right_hand_joints=right_hand_joints,
                    )
                    last_sent_motion_token = motion_token
                    last_sent_left_hand_joints = left_hand_joints
                    last_sent_right_hand_joints = right_hand_joints
                    if zmq_frame_counter % 50 == 0:
                        print_green(
                            f"ZMQ: Sent latent action - "
                            f"frame: {frame_index[0]}, "
                            f"token shape: {motion_token.shape}"
                        )

                action_chunk_index = min(action_chunk_index + 1, config.action_horizon - 1)

            end_time = time.monotonic()

            if config.verbose_timing:
                telemetry.log_timing_info(context="VLA Inference Loop", threshold=0.0)
            elif (end_time - t_start) > (1 / config.rate):
                telemetry.log_timing_info(
                    context="VLA Inference Loop Missed", threshold=0.001
                )

            _sleep_remaining(t_start, loop_period)

    except KeyboardInterrupt:
        print("VLA inference loop terminated by user")

    finally:
        inference_stop_event.set()
        inference_worker_thread.join(timeout=(config.policy_timeout_ms / 1000.0) + 2.0)
        if inference_worker_thread.is_alive():
            print("WARNING: inference worker did not stop before trace finalization")
        if trace_recorder is not None:
            trace_recorder.close()
            print_green(f"Deployment trace complete: {trace_recorder.run_dir}")
        zmq_socket.close()
        zmq_context.term()
        state_subscriber.close()
        if trace_state_subscriber is not None:
            trace_state_subscriber.close()
        if tactile_subscriber is not None:
            tactile_subscriber.close()
        keyboard_listener.close()
        print("Shutdown complete.")


def _sleep_remaining(t_start: float, loop_period: float):
    """Sleep for the remainder of the loop period."""
    elapsed = time.monotonic() - t_start
    remaining = loop_period - elapsed
    if remaining > 0:
        time.sleep(remaining)


if __name__ == "__main__":
    config = tyro.cli(InferenceConfig)
    main(config)
