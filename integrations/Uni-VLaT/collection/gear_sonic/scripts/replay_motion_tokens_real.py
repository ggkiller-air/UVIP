#!/usr/bin/env python3
"""Safely replay one recorded SONIC motion-token segment on a real G1.

The operator remains responsible for enabling and stopping low-level control.
This process never starts control or motion automatically.  It preloads and
serializes the complete segment before binding the realtime publisher, holds
the current reference at 50 Hz, monitors G1 feedback, and aborts to PLANNER on
stale feedback, high motor temperature, or a missed realtime deadline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import select
import sys
import time

import numpy as np
import pandas as pd
import zmq


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.scripts.replay_motion_tokens import (  # noqa: E402
    pack_latent_action_message,
)
from gear_sonic.utils.data_collection.zmq_state_subscriber import (  # noqa: E402
    ZMQStateSubscriber,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
)


@dataclass(frozen=True)
class ReplaySegment:
    messages: tuple[bytes, ...]
    tokens: np.ndarray
    left_hands: np.ndarray
    right_hands: np.ndarray
    frame_indices: np.ndarray
    source_timestamps: np.ndarray


def _stack_column(df: pd.DataFrame, name: str, width: int) -> np.ndarray:
    try:
        value = np.stack(df[name].map(np.asarray).to_numpy()).astype(np.float32)
    except Exception as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
    if value.shape != (len(df), width):
        raise ValueError(f"{name} must have shape ({len(df)}, {width}), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return value


def load_segment(path: Path, start: int, end: int, rate: float) -> ReplaySegment:
    df = pd.read_parquet(path)
    required = {
        "action.motion_token",
        "teleop.left_hand_joints",
        "teleop.right_hand_joints",
        "frame_index",
        "timestamp",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing parquet columns: {sorted(missing)}")
    if end < 0:
        end = len(df)
    if not 0 <= start < end <= len(df):
        raise ValueError(f"invalid frame range [{start}, {end}) for {len(df)} rows")

    selected = df.iloc[start:end].reset_index(drop=True)
    tokens = _stack_column(selected, "action.motion_token", 64)
    left = _stack_column(selected, "teleop.left_hand_joints", 7)
    right = _stack_column(selected, "teleop.right_hand_joints", 7)
    frames = selected["frame_index"].to_numpy(dtype=np.int64)
    timestamps = selected["timestamp"].to_numpy(dtype=np.float64)
    if not np.isfinite(timestamps).all():
        raise ValueError("timestamp contains NaN or Inf")
    if len(timestamps) > 1:
        expected = 1.0 / rate
        error = np.abs(np.diff(timestamps) - expected)
        if float(error.max()) > 1e-4:
            raise ValueError(
                f"source timestamps are not {rate:g} Hz; max period error={error.max():.6f}s"
            )

    messages = tuple(
        pack_latent_action_message(tokens[i], frames[i], left[i], right[i])
        for i in range(len(selected))
    )
    return ReplaySegment(messages, tokens, left, right, frames, timestamps)


def load_dataset_initial_pose(dataset: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parquets = sorted((dataset / "data").glob("chunk-*/episode_*.parquet"))
    if not parquets:
        raise ValueError(f"no episode parquet found under {dataset}")
    tokens: list[np.ndarray] = []
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    columns = [
        "action.motion_token",
        "teleop.left_hand_joints",
        "teleop.right_hand_joints",
    ]
    for parquet in parquets:
        row = pd.read_parquet(parquet, columns=columns).iloc[0]
        tokens.append(np.asarray(row[columns[0]], dtype=np.float32))
        left.append(np.asarray(row[columns[1]], dtype=np.float32))
        right.append(np.asarray(row[columns[2]], dtype=np.float32))
    initial = (
        np.mean(np.stack(tokens), axis=0, dtype=np.float64).astype(np.float32),
        np.mean(np.stack(left), axis=0, dtype=np.float64).astype(np.float32),
        np.mean(np.stack(right), axis=0, dtype=np.float64).astype(np.float32),
    )
    if initial[0].shape != (64,) or initial[1].shape != (7,) or initial[2].shape != (7,):
        raise ValueError("invalid dataset initial-pose dimensions")
    if not all(np.isfinite(value).all() for value in initial):
        raise ValueError("dataset initial pose contains NaN or Inf")
    return initial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="exclusive; -1 replays the full episode")
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--zmq-host", default="127.0.0.1")
    parser.add_argument("--zmq-port", type=int, default=5556)
    parser.add_argument("--state-port", type=int, default=5557)
    parser.add_argument("--ramp-sec", type=float, default=2.0)
    parser.add_argument("--temperature-limit", type=float, default=75.0)
    parser.add_argument("--state-timeout-sec", type=float, default=0.5)
    parser.add_argument("--late-abort-ms", type=float, default=20.0)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


class RealReplay:
    def __init__(self, args: argparse.Namespace, segment: ReplaySegment, initial_pose):
        self.args = args
        self.segment = segment
        self.initial_pose = initial_pose
        self.period = 1.0 / args.rate
        self.mode = "OFF"
        self.current_message: bytes | None = None
        self.current_token: np.ndarray | None = None
        self.current_left: np.ndarray | None = None
        self.current_right: np.ndarray | None = None
        self.replaying = False
        self.paused = True
        self.replay_index = 0
        self.latest_state: dict | None = None
        self.latest_state_time: float | None = None
        self.records: list[dict] = []

        self.context = zmq.Context()
        self.publisher = self.context.socket(zmq.PUB)
        self.publisher.bind(f"tcp://{args.zmq_host}:{args.zmq_port}")
        self.state = ZMQStateSubscriber(host=args.zmq_host, port=args.state_port)

    def send_command(self, start: bool, planner: bool) -> None:
        self.publisher.send(build_command_message(start, not start, planner))
        time.sleep(0.02)
        self.mode = "PLANNER" if start and planner else "POSE" if start else "OFF"

    def poll_state(self) -> None:
        state = self.state.get_msg()
        if state is not None:
            self.latest_state = state
            self.latest_state_time = time.monotonic()

    def state_is_safe(self, require_fresh: bool = True) -> tuple[bool, str]:
        self.poll_state()
        if self.latest_state_time is None:
            return (not require_fresh, "尚未收到 G1 state")
        age = time.monotonic() - self.latest_state_time
        if require_fresh and age > self.args.state_timeout_sec:
            return False, f"G1 state 已中断 {age:.3f}s"
        temperatures = np.asarray(
            self.latest_state.get("motor_temperature", []), dtype=np.float32
        )
        if temperatures.shape != (58,) or not np.isfinite(temperatures).all():
            return False, f"motor_temperature 形状无效：{temperatures.shape}"
        maximum = float(temperatures.max())
        if maximum >= self.args.temperature_limit:
            return False, f"电机温度 {maximum:.1f}C >= {self.args.temperature_limit:.1f}C"
        return True, f"state age={age * 1000:.1f}ms, max temp={maximum:.1f}C"

    def abort_to_planner(self, reason: str) -> None:
        self.replaying = False
        self.paused = True
        self.current_message = None
        if self.mode == "OFF":
            print(f"\n[ABORT] {reason}；底层控制原本未启动", flush=True)
            return
        if self.mode != "PLANNER":
            self.send_command(start=True, planner=True)
        print(f"\n[ABORT -> PLANNER] {reason}", flush=True)

    def publish_pose(self, token: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
        self.current_token = token.astype(np.float32, copy=True)
        self.current_left = left.astype(np.float32, copy=True)
        self.current_right = right.astype(np.float32, copy=True)
        self.current_message = pack_latent_action_message(
            self.current_token, np.array([0], dtype=np.int64), self.current_left, self.current_right
        )
        self.publisher.send(self.current_message)

    def ramp(self, start_pose, target_pose, seconds: float) -> bool:
        steps = max(1, int(round(seconds * self.args.rate)))
        deadline = time.monotonic()
        for index in range(steps):
            alpha = (index + 1) / steps
            eased = 0.5 - 0.5 * np.cos(np.pi * alpha)
            values = tuple(
                ((1.0 - eased) * start + eased * target).astype(np.float32)
                for start, target in zip(start_pose, target_pose)
            )
            self.publish_pose(*values)
            if index % 5 == 0:
                safe, detail = self.state_is_safe(require_fresh=True)
                if not safe:
                    self.abort_to_planner(f"初始化过渡中止：{detail}")
                    return False
            deadline += self.period
            time.sleep(max(0.0, deadline - time.monotonic()))
        return True

    def initialize_pose(self) -> None:
        if self.mode != "PLANNER":
            print("[拒绝] 先输入 k，让 G1 在 PLANNER 模式稳定站立", flush=True)
            return
        safe, detail = self.state_is_safe(require_fresh=True)
        if not safe:
            print(f"[拒绝] {detail}", flush=True)
            return
        print(f"切换 POSE；发送数据集初始 token（{detail}）", flush=True)
        self.send_command(start=True, planner=False)
        time.sleep(0.25)
        self.publish_pose(*self.initial_pose)
        deadline = time.monotonic()
        for _ in range(int(round(self.args.rate))):
            self.publisher.send(self.current_message)
            safe, detail = self.state_is_safe(require_fresh=True)
            if not safe:
                self.abort_to_planner(f"初始姿态保持中止：{detail}")
                return
            deadline += self.period
            time.sleep(max(0.0, deadline - time.monotonic()))
        first_pose = (
            self.segment.tokens[0], self.segment.left_hands[0], self.segment.right_hands[0]
        )
        if not self.ramp(self.initial_pose, first_pose, self.args.ramp_sec):
            return
        self.replay_index = 0
        self.paused = True
        duration = len(self.segment.messages) / self.args.rate
        print(
            f"初始姿态完成；正在保持 {self.args.parquet.stem} 首帧。"
            f"输入 r 开始 {duration:.1f} 秒回放。",
            flush=True,
        )

    def process_input(self, command: str) -> bool:
        if command == "":
            return True
        if command in {"h", "help"}:
            print(
                "k=启动/切回稳定站立  i=进入首帧  r=开始/重来  "
                "p=暂停/继续  q=中断并回站立  STOP=阻尼停止并退出",
                flush=True,
            )
        elif command == "k":
            self.replaying = False
            self.paused = True
            self.current_message = None
            self.send_command(start=True, planner=True)
            print("已发送 PLANNER 启动/站立命令；确认机器人稳定后输入 i", flush=True)
        elif command == "i":
            self.initialize_pose()
        elif command == "r":
            if self.mode != "POSE" or self.current_message is None:
                print("[拒绝] 先完成 k、i", flush=True)
                return True
            safe, detail = self.state_is_safe(require_fresh=True)
            if not safe:
                print(f"[拒绝] {detail}", flush=True)
                return True
            self.replay_index = 0
            self.replaying = True
            self.paused = False
            self.records.clear()
            print(f"开始回放 {len(self.segment.messages)} 帧（{detail}）", flush=True)
        elif command == "p":
            if not self.replaying:
                print("当前没有正在进行的回放", flush=True)
            else:
                self.paused = not self.paused
                print("PAUSED：保持当前 token" if self.paused else "RESUMED", flush=True)
        elif command == "q":
            self.abort_to_planner("operator requested abort")
        elif command == "STOP":
            self.replaying = False
            self.paused = True
            self.current_message = None
            self.send_command(start=False, planner=self.mode == "PLANNER")
            print("已发送阻尼停止；请扶住机器人。", flush=True)
            return False
        else:
            print(f"未知命令：{command!r}；输入 h 查看帮助", flush=True)
        return True

    def write_results(self) -> None:
        self.args.log_dir.mkdir(parents=True, exist_ok=True)
        records_path = self.args.log_dir / "publisher_timing.jsonl"
        records_path.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in self.records)
        )
        lateness = np.array([item["lateness_ms"] for item in self.records], dtype=float)
        summary = {
            "source": str(self.args.parquet.resolve()),
            "frame_range": [self.args.start_frame, self.args.end_frame],
            "rate_hz": self.args.rate,
            "sent_frames": len(self.records),
            "completed": len(self.records) == len(self.segment.messages),
        }
        if len(lateness):
            summary["lateness_ms"] = {
                "p50": float(np.percentile(lateness, 50)),
                "p95": float(np.percentile(lateness, 95)),
                "p99": float(np.percentile(lateness, 99)),
                "max": float(lateness.max()),
            }
        (self.args.log_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(f"诊断日志：{self.args.log_dir}", flush=True)

    def run(self) -> int:
        time.sleep(1.0)
        print("\n真机 token replay 已就绪；当前不会自动上刚度或运动。", flush=True)
        self.process_input("help")
        print("输入命令后按 Enter。", flush=True)
        deadline = time.monotonic()
        running = True
        try:
            while running:
                self.poll_state()
                readable, _, _ = select.select([sys.stdin], [], [], 0)
                if readable:
                    running = self.process_input(sys.stdin.readline().strip())
                    deadline = time.monotonic()
                    continue

                now = time.monotonic()
                if self.mode == "POSE" and self.current_message is not None:
                    if self.replaying and not self.paused:
                        lateness_ms = max(0.0, (now - deadline) * 1000.0)
                        if lateness_ms > self.args.late_abort_ms:
                            self.abort_to_planner(
                                f"publisher lateness {lateness_ms:.2f}ms > "
                                f"{self.args.late_abort_ms:.2f}ms"
                            )
                            deadline = time.monotonic()
                            continue
                        safe, detail = self.state_is_safe(require_fresh=True)
                        if not safe:
                            self.abort_to_planner(detail)
                            deadline = time.monotonic()
                            continue
                        self.current_message = self.segment.messages[self.replay_index]
                        self.current_token = self.segment.tokens[self.replay_index]
                        self.current_left = self.segment.left_hands[self.replay_index]
                        self.current_right = self.segment.right_hands[self.replay_index]
                        self.publisher.send(self.current_message)
                        temperature = float(
                            np.max(np.asarray(self.latest_state["motor_temperature"]))
                        )
                        self.records.append(
                            {
                                "replay_frame": self.replay_index,
                                "source_frame": int(
                                    self.segment.frame_indices[self.replay_index]
                                ),
                                "send_monotonic_ns": time.monotonic_ns(),
                                "lateness_ms": lateness_ms,
                                "max_motor_temperature_c": temperature,
                            }
                        )
                        self.replay_index += 1
                        if self.replay_index == len(self.segment.messages):
                            self.replaying = False
                            self.paused = True
                            self.write_results()
                            print(
                                "回放完成；正在保持最后一帧。输入 q 回稳定站立，"
                                "不要直接杀进程。",
                                flush=True,
                            )
                    else:
                        self.publisher.send(self.current_message)

                deadline += self.period
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                elif not (self.replaying and not self.paused):
                    deadline = time.monotonic()
        except KeyboardInterrupt:
            if self.mode == "POSE":
                self.abort_to_planner("Ctrl-C")
            print("\n已退出 publisher；若仍在 PLANNER，请稳定后再停止底层控制。")
        finally:
            if self.records:
                self.write_results()
            self.state.close()
            self.publisher.close(linger=0)
            self.context.term()
        return 0


def main() -> int:
    args = parse_args()
    args.parquet = args.parquet.resolve()
    args.dataset = args.dataset.resolve()
    if args.rate <= 0 or args.ramp_sec <= 0 or args.late_abort_ms <= 0:
        raise ValueError("rate, ramp-sec and late-abort-ms must be positive")
    if args.log_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_dir = (
            REPO_ROOT
            / "outputs"
            / "replay_diagnostics"
            / f"sweep_{args.parquet.stem}_{stamp}"
        )
    else:
        args.log_dir = args.log_dir.resolve()

    print("预加载并严格校验 parquet；此阶段不会连接或控制 G1。", flush=True)
    segment = load_segment(args.parquet, args.start_frame, args.end_frame, args.rate)
    args.end_frame = args.start_frame + len(segment.messages)
    initial_pose = load_dataset_initial_pose(args.dataset)
    duration = len(segment.messages) / args.rate
    print(
        f"校验通过：{len(segment.messages)} 帧，{duration:.2f}s，"
        f"token={segment.tokens.shape}，hands={segment.left_hands.shape}",
        flush=True,
    )
    if args.validate_only:
        return 0
    return RealReplay(args, segment, initial_pose).run()


if __name__ == "__main__":
    raise SystemExit(main())
