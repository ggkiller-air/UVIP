#!/usr/bin/env python3
"""Batch replay SONIC motion-token episodes through C++ deploy into MuJoCo videos.

Unlike ``replay_state_mujoco.py``, this runs the recorded 64-d motion tokens
through the real C++ decoder/WBC stack.  Each episode is isolated by stopping
streaming, resetting MuJoCo, holding the first token while the robot settles,
and then replaying frame zero onward at the dataset rate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
import mujoco
import numpy as np
import pandas as pd
import zmq


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.scripts.replay_motion_tokens import pack_latent_action_message  # noqa: E402
from gear_sonic.utils.mujoco_sim.base_sim import BaseSimulator  # noqa: E402
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig  # noqa: E402
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message  # noqa: E402


READY_MARKER = "Init Done"
RESTART_COUNT_ENV = "SONIC_BATCH_REPLAY_RESTART_COUNT"


class PlannerStandError(RuntimeError):
    """The previous episode left controller history too corrupted to recover in-place."""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Replay all dataset motion-token episodes through C++ WBC and record MuJoCo"
    )
    ap.add_argument("dataset", type=Path, help="LeRobot dataset directory")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="episode indices to render (default: every episode)",
    )
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--planner-settle-sec", type=float, default=5.0)
    ap.add_argument("--settle-sec", type=float, default=3.0)
    ap.add_argument("--post-hold-sec", type=float, default=0.5)
    ap.add_argument("--mode-switch-sec", type=float, default=0.25)
    ap.add_argument("--startup-timeout-sec", type=float, default=45.0)
    # The stock G1 scene's offscreen framebuffer is 640x480.
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera-distance", type=float, default=2.4)
    ap.add_argument("--camera-azimuth", type=float, default=120.0)
    ap.add_argument("--camera-elevation", type=float, default=-22.0)
    ap.add_argument("--zmq-port", type=int, default=5556)
    ap.add_argument("--max-auto-restarts", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def dataset_episodes(dataset: Path) -> list[dict]:
    path = dataset / "meta" / "episodes.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing episode metadata: {path}")
    episodes = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for expected, episode in enumerate(episodes):
        if episode["episode_index"] != expected:
            raise ValueError(
                f"episode metadata is not contiguous: expected {expected}, "
                f"got {episode['episode_index']}"
            )
    return episodes


def episode_parquet(dataset: Path, episode_index: int) -> Path:
    return (
        dataset
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {path}")
    return writer


def make_pose_message(row: pd.Series) -> bytes:
    left = np.asarray(row["teleop.left_hand_joints"], dtype=np.float32)
    right = np.asarray(row["teleop.right_hand_joints"], dtype=np.float32)
    return pack_latent_action_message(
        motion_token=np.asarray(row["action.motion_token"], dtype=np.float32),
        frame_index=np.array([int(row["frame_index"])], dtype=np.int64),
        left_hand_joints=left,
        right_hand_joints=right,
    )


def load_episode_messages(parquet: Path) -> list[bytes]:
    """Load and serialize an episode before the realtime controller starts.

    The C++ deploy treats a LowState gap longer than 500 ms as a hard safety
    failure.  Large parquet files (episode 18 is roughly 13k frames) take long
    enough to load/serialize that doing this between physics ticks disconnects
    the controller.  Preloading keeps all disk and pandas work outside the
    realtime simulation window.
    """
    df = pd.read_parquet(parquet)
    required = {
        "action.motion_token",
        "teleop.left_hand_joints",
        "teleop.right_hand_joints",
        "frame_index",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{parquet} missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"empty episode: {parquet}")
    return [make_pose_message(row) for _, row in df.iterrows()]


class BatchRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = args.output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.deploy_log_path = self.output_dir / "deploy.log"
        self.deploy_process: subprocess.Popen | None = None
        self.deploy_log = None

        # Keep the object allocated because DefaultEnv expects the attribute,
        # but disable its force before the first physics step.
        sim_config = SimLoopConfig(enable_onscreen=False, enable_offscreen=True, verbose=False)
        wbc_config = sim_config.load_wbc_yaml()
        wbc_config["ENABLE_ELASTIC_BAND"] = True
        wbc_config["ENABLE_ONSCREEN"] = False
        wbc_config["ENABLE_OFFSCREEN"] = True
        wbc_config["PRINT_SCENE_INFORMATION"] = False

        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.distance = args.camera_distance
        camera.azimuth = args.camera_azimuth
        camera.elevation = args.camera_elevation
        camera.lookat[:] = (0.0, 0.0, 0.75)

        # Instantiate BaseSimulator directly: SimulatorFactory intentionally exposes only
        # the head-camera publishing path and does not forward custom recording cameras.
        self.sim = BaseSimulator(
            config=wbc_config,
            env_name="default",
            onscreen=False,
            offscreen=True,
            enable_image_publish=False,
            camera_configs={
                "third_person": {
                    "height": args.height,
                    "width": args.width,
                    "params": camera,
                }
            },
        )
        self.env = self.sim.sim_env
        self.env.elastic_band.enable = False
        camera.trackbodyid = self.env.mj_model.body("pelvis").id
        # Preserve falls in the recording instead of silently resetting them.
        self.env.check_fall = lambda: None

        self.sim_dt = float(self.env.sim_dt)
        self.steps_per_frame = int(round((1.0 / args.fps) / self.sim_dt))
        if not np.isclose(self.steps_per_frame * self.sim_dt, 1.0 / args.fps):
            raise ValueError("video/control FPS must be an integer multiple of simulation rate")
        self.next_step_deadline = time.monotonic()

        self.zmq_context = zmq.Context()
        self.publisher = self.zmq_context.socket(zmq.PUB)
        self.publisher.bind(f"tcp://localhost:{args.zmq_port}")

    def step_physics(self, count: int = 1) -> None:
        for _ in range(count):
            self.env.sim_step()
            self.next_step_deadline += self.sim_dt
            remaining = self.next_step_deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            elif remaining < -0.25:
                # Do not try to catch up a long initialization/rendering stall.
                self.next_step_deadline = time.monotonic()

    def render_frame(self, episode: int, phase: str, frame: int, total: int) -> np.ndarray:
        renderer = self.env.renderers["third_person"]
        camera = self.env.camera_configs["third_person"]["params"]
        renderer.update_scene(self.env.mj_data, camera=camera)
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        label = f"desk_sweep  episode {episode:06d}  {phase}  frame {frame}/{total}"
        cv2.rectangle(bgr, (0, 0), (self.args.width, 42), (20, 20, 20), -1)
        cv2.putText(
            bgr,
            label,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        if self.env.mj_data.qpos[2] < 0.45:
            cv2.putText(
                bgr,
                "FALL / LOW BASE",
                (16, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (20, 20, 240),
                2,
                cv2.LINE_AA,
            )
        return bgr

    def video_tick(
        self,
        writer: cv2.VideoWriter | None,
        message: bytes | None,
        episode: int,
        phase: str,
        frame: int,
        total: int,
    ) -> None:
        if message is not None:
            self.publisher.send(message)
        self.step_physics(self.steps_per_frame)
        if writer is not None:
            writer.write(self.render_frame(episode, phase, frame, total))

    def launch_deploy(self) -> None:
        deploy_dir = REPO_ROOT / "gear_sonic_deploy"
        binary = deploy_dir / "target" / "release" / "g1_deploy_onnx_ref"
        if not binary.exists():
            raise FileNotFoundError(f"deploy binary not found: {binary}")

        decoder = deploy_dir / "policy" / "release" / "model_decoder.onnx"
        encoder = deploy_dir / "policy" / "release" / "model_encoder.onnx"
        obs_config = deploy_dir / "policy" / "release" / "observation_config.yaml"
        planner = deploy_dir / "planner" / "target_vel" / "V2" / "planner_sonic.onnx"
        motion = deploy_dir / "reference" / "example"
        for required in (decoder, encoder, obs_config, planner, motion):
            if not required.exists():
                raise FileNotFoundError(f"missing deploy asset: {required}")

        command = (
            "source scripts/setup_env.sh >/dev/null 2>&1; "
            "exec stdbuf -oL -eL target/release/g1_deploy_onnx_ref "
            f"lo {decoder.relative_to(deploy_dir)} {motion.relative_to(deploy_dir)} "
            f"--obs-config {obs_config.relative_to(deploy_dir)} "
            f"--encoder-file {encoder.relative_to(deploy_dir)} "
            f"--planner-file {planner.relative_to(deploy_dir)} "
            f"--input-type zmq_manager --output-type all --zmq-host localhost "
            "--disable-crc-check"
        )
        self.deploy_log = self.deploy_log_path.open("w", buffering=1)
        self.deploy_process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=deploy_dir,
            stdin=subprocess.DEVNULL,
            stdout=self.deploy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.args.startup_timeout_sec
        while time.monotonic() < deadline:
            self.step_physics(max(1, int(round(0.1 / self.sim_dt))))
            if self.deploy_process.poll() is not None:
                raise RuntimeError(
                    f"C++ deploy exited with {self.deploy_process.returncode}; "
                    f"see {self.deploy_log_path}"
                )
            text = self.deploy_log_path.read_text(errors="replace")
            if READY_MARKER in text:
                # Let SUB/PUB discovery and controller threads settle.
                self.step_physics(int(round(2.0 / self.sim_dt)))
                return
        raise TimeoutError(f"C++ deploy did not become ready; see {self.deploy_log_path}")

    def reset_episode(self, first_message: bytes, episode: int, writer: cv2.VideoWriter) -> None:
        # Do not send C++ `stop` between episodes: it terminates the control state machine.
        # A PLANNER mode switch performs the intended safety reset while control stays alive.
        self.env.reset()
        self.env.mj_data.qvel[:] = 0.0
        self.env.mj_data.qacc[:] = 0.0
        self.env.mj_data.ctrl[:] = 0.0
        self.env.mj_data.xfrc_applied[:] = 0.0
        self.env.torques[:] = 0.0
        mujoco.mj_forward(self.env.mj_model, self.env.mj_data)

        # Match the interactive deployment sequence: `k` starts the controller in
        # PLANNER/IDLE so the lower body establishes balance, then `i` switches to POSE.
        planner_start = build_command_message(start=True, stop=False, planner=True)
        planner_ticks = max(1, int(round(self.args.planner_settle_sec * self.args.fps)))
        for i in range(planner_ticks):
            self.video_tick(
                None,
                planner_start if i == 0 else None,
                episode,
                "planner",
                i + 1,
                planner_ticks,
            )
        if float(self.env.mj_data.qpos[2]) < 0.6:
            raise PlannerStandError(
                f"episode {episode}: planner failed to establish standing pose "
                f"(base z={float(self.env.mj_data.qpos[2]):.3f} m)"
            )

        start = build_command_message(start=True, stop=False, planner=False)
        # A mode switch clears the C++ streamed-motion buffers. Send it exactly once,
        # then wait before publishing pose data (same ordering as run_vla_inference.py).
        switch_ticks = max(1, int(round(self.args.mode_switch_sec * self.args.fps)))
        for i in range(switch_ticks):
            self.video_tick(
                writer,
                start if i == 0 else None,
                episode,
                "start",
                i + 1,
                switch_ticks,
            )

        settle_ticks = max(1, int(round(self.args.settle_sec * self.args.fps)))
        for i in range(settle_ticks):
            self.video_tick(writer, first_message, episode, "settle", i + 1, settle_ticks)

    def run_episode(self, episode: int, messages: list[bytes], video_path: Path) -> dict:
        writer = open_video_writer(
            video_path, self.args.fps, self.args.width, self.args.height
        )
        min_height = float("inf")
        try:
            self.reset_episode(messages[0], episode, writer)
            min_height = min(min_height, float(self.env.mj_data.qpos[2]))
            total = len(messages)
            for i, message in enumerate(messages):
                self.video_tick(writer, message, episode, "replay", i + 1, total)
                min_height = min(min_height, float(self.env.mj_data.qpos[2]))
            hold_ticks = max(0, int(round(self.args.post_hold_sec * self.args.fps)))
            for i in range(hold_ticks):
                self.video_tick(writer, messages[-1], episode, "hold", i + 1, hold_ticks)
                min_height = min(min_height, float(self.env.mj_data.qpos[2]))
        finally:
            writer.release()

        return {
            "episode_index": episode,
            "source_frames": len(messages),
            "video_frames": int(
                round(self.args.mode_switch_sec * self.args.fps)
                + round(self.args.settle_sec * self.args.fps)
                + len(messages)
                + round(self.args.post_hold_sec * self.args.fps)
            ),
            "fps": self.args.fps,
            "min_base_height": min_height,
            "video": video_path.name,
        }

    def close(self) -> None:
        try:
            if self.deploy_process is not None and self.deploy_process.poll() is None:
                os.killpg(self.deploy_process.pid, signal.SIGINT)
                try:
                    self.deploy_process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(self.deploy_process.pid, signal.SIGTERM)
                    self.deploy_process.wait(timeout=5)
        finally:
            if self.deploy_log is not None:
                self.deploy_log.close()
            self.publisher.close(linger=0)
            self.zmq_context.term()
            for renderer in self.env.renderers.values():
                renderer.close()
            self.sim.close()


def main() -> int:
    args = parse_args()
    args.dataset = args.dataset.resolve()
    args.output_dir = args.output_dir.resolve()
    episodes = dataset_episodes(args.dataset)
    selected = list(range(len(episodes))) if args.episodes is None else args.episodes
    invalid = sorted(set(selected) - set(range(len(episodes))))
    if invalid:
        raise ValueError(f"episode indices out of range: {invalid}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    completed: dict[int, dict] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                completed[int(item["episode_index"])] = item

    todo = []
    for episode in selected:
        video = args.output_dir / f"episode_{episode:06d}.mp4"
        if not args.overwrite and episode in completed and video.exists() and video.stat().st_size > 0:
            print(f"[skip] episode {episode}: already complete", flush=True)
        else:
            todo.append(episode)
    if not todo:
        print("All requested episodes are already complete.")
        return 0

    print(f"Preloading {len(todo)} episode(s) before realtime control starts", flush=True)
    episode_messages: dict[int, list[bytes]] = {}
    for position, episode in enumerate(todo, start=1):
        parquet = episode_parquet(args.dataset, episode)
        episode_messages[episode] = load_episode_messages(parquet)
        print(
            f"[preload {position}/{len(todo)}] episode {episode}: "
            f"{len(episode_messages[episode])} frames",
            flush=True,
        )

    print(
        f"Rendering {len(todo)} episode(s) from {args.dataset} to {args.output_dir}",
        flush=True,
    )
    runner = BatchRunner(args)
    restart_reason: PlannerStandError | None = None
    try:
        runner.launch_deploy()
        for position, episode in enumerate(todo, start=1):
            parquet = episode_parquet(args.dataset, episode)
            video = args.output_dir / f"episode_{episode:06d}.mp4"
            print(
                f"[episode {position}/{len(todo)}] {episode}: {parquet.name} -> {video.name}",
                flush=True,
            )
            result = runner.run_episode(episode, episode_messages[episode], video)
            completed[episode] = result
            manifest_path.write_text(
                "".join(json.dumps(completed[i], sort_keys=True) + "\n" for i in sorted(completed))
            )
            print(
                f"[done] episode {episode}: {result['source_frames']} source frames, "
                f"min base z={result['min_base_height']:.3f} m",
                flush=True,
            )
    except PlannerStandError as exc:
        restart_reason = exc
        print(f"[auto-restart] {exc}", flush=True)
    finally:
        runner.close()

    if restart_reason is not None:
        restart_count = int(os.environ.get(RESTART_COUNT_ENV, "0")) + 1
        if restart_count > args.max_auto_restarts:
            raise RuntimeError(
                f"exceeded {args.max_auto_restarts} automatic controller restarts"
            ) from restart_reason
        print(
            f"[auto-restart] restarting simulator + C++ deploy "
            f"({restart_count}/{args.max_auto_restarts}) and resuming manifest",
            flush=True,
        )
        new_env = os.environ.copy()
        new_env[RESTART_COUNT_ENV] = str(restart_count)
        os.execve(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            new_env,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
