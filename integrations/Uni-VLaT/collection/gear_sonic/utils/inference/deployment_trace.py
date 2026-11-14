"""Lossless deployment traces for policy observations and executed actions.

The recorder deliberately sits on both sides of action-chunk selection:

* one NPZ file per policy request stores the exact observation sent to the
  PolicyServer and its complete returned action chunk;
* chunked NPZ files store every latent action actually published to SONIC,
  together with the chunk id/index and contemporaneous robot qpos feedback.

All writes happen on a background thread.  Records are never intentionally
dropped: if storage cannot keep up, producers back-pressure instead of silently
losing evaluation evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np


TRACE_SCHEMA_VERSION = 1


def _json_safe(value: Any) -> Any:
    """Convert metadata to JSON without hiding unsupported values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return repr(value)


def snapshot_tree(value: Any, prefix: str = "root") -> tuple[dict[str, np.ndarray], dict]:
    """Copy a nested observation/action tree into pickle-free NPZ components."""
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"array_paths": {}, "scalars": {}}

    def visit(item: Any, path: tuple[str, ...]) -> None:
        logical_path = "/".join(path)
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                visit(item[key], (*path, str(key)))
            return

        if item is None:
            metadata["scalars"][logical_path] = None
            return

        if isinstance(item, (str, int, float, bool, np.generic)):
            metadata["scalars"][logical_path] = _json_safe(item)
            return

        array = np.asarray(item)
        if array.dtype == object:
            # Language annotations commonly arrive as nested Python strings.
            # Convert those to Unicode, but reject arbitrary objects because
            # loading them would require allow_pickle=True.
            try:
                array = array.astype(np.str_)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"unsupported object array at {logical_path}") from exc

        key = f"array_{len(arrays):04d}"
        arrays[key] = np.array(array, copy=True)
        metadata["array_paths"][key] = logical_path

    visit(value, (prefix,))
    return arrays, metadata


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> str:
    """Write a pickle-free NPZ atomically and return its SHA-256."""
    temporary = path.with_name(f".{path.name}.tmp")
    payload = dict(arrays)
    payload["__metadata_json__"] = np.asarray(
        json.dumps(_json_safe(metadata), sort_keys=True, separators=(",", ":"))
    )
    with temporary.open("wb") as stream:
        # Deliberately uncompressed: stereo observations are already image-like,
        # and predictable low write latency is more important during control.
        np.savez(stream, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ExecutedAction:
    """One pose action put on the ZMQ wire to SONIC."""

    wall_time_ns: int
    monotonic_time_ns: int
    publish_sequence: int
    protocol_frame_index: int
    inference_id: int
    chunk_index: int
    source: str
    motion_token: np.ndarray
    left_hand_joints: np.ndarray
    right_hand_joints: np.ndarray
    qpos: np.ndarray
    qpos_target: np.ndarray
    wbc_action: np.ndarray
    body_dq: np.ndarray
    qpos_valid: bool
    qpos_state_timestamp: float
    feedback_index: int
    feedback_sample_monotonic_ns: int


class DeploymentTraceRecorder:
    """Asynchronous, lossless recorder for one real/sim deployment run."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        manifest: dict,
        execution_batch_size: int = 250,
        queue_size: int = 64,
    ) -> None:
        self.run_dir = Path(run_dir).expanduser().absolute()
        if self.run_dir.exists():
            raise FileExistsError(f"deployment trace directory already exists: {self.run_dir}")
        if execution_batch_size <= 0:
            raise ValueError("execution_batch_size must be positive")

        self.inference_dir = self.run_dir / "inference"
        self.executed_dir = self.run_dir / "executed"
        self.inference_dir.mkdir(parents=True)
        self.executed_dir.mkdir()

        self._execution_batch_size = int(execution_batch_size)
        self._execution_buffer: list[ExecutedAction] = []
        self._execution_part = 0
        self._publish_sequence = 0
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._writer_error: BaseException | None = None
        self._closed = False
        self._counts = {"inference": 0, "executed": 0, "execution_parts": 0}
        self._index_lock = threading.Lock()

        self._manifest = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "created_wall_time_ns": time.time_ns(),
            **_json_safe(manifest),
        }
        (self.run_dir / "manifest.json").write_text(
            json.dumps(self._manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        self._writer = threading.Thread(
            target=self._writer_loop,
            name="deployment-trace-writer",
            daemon=False,
        )
        self._writer.start()

    def _check_writer(self) -> None:
        if self._writer_error is not None:
            raise RuntimeError("deployment trace writer failed") from self._writer_error
        if self._closed:
            raise RuntimeError("deployment trace recorder is closed")

    def _enqueue(self, item: tuple) -> None:
        """Enqueue without ever silently dropping, while surfacing writer death."""
        while True:
            self._check_writer()
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def record_inference(
        self,
        *,
        inference_id: int,
        observation_arrays: dict[str, np.ndarray],
        observation_metadata: dict,
        action: dict | None,
        info: Any,
        metadata: dict,
    ) -> None:
        """Queue one exact policy request/result pair for durable storage."""
        self._check_writer()
        action_arrays, action_metadata = snapshot_tree(action or {}, prefix="action")
        observation_arrays = {
            f"obs_{key}": value for key, value in observation_arrays.items()
        }
        action_arrays = {f"act_{key}": value for key, value in action_arrays.items()}
        observation_metadata = {
            **observation_metadata,
            "array_paths": {
                f"obs_{key}": path
                for key, path in observation_metadata["array_paths"].items()
            },
        }
        action_metadata = {
            **action_metadata,
            "array_paths": {
                f"act_{key}": path for key, path in action_metadata["array_paths"].items()
            },
        }
        arrays = {**observation_arrays, **action_arrays}
        combined_metadata = {
            **_json_safe(metadata),
            "inference_id": int(inference_id),
            "observation": observation_metadata,
            "action": action_metadata,
            "policy_info": _json_safe(info),
        }
        self._enqueue(("inference", int(inference_id), arrays, combined_metadata))

    def record_executed_action(
        self,
        *,
        protocol_frame_index: int,
        inference_id: int,
        chunk_index: int,
        source: str,
        motion_token: np.ndarray,
        left_hand_joints: np.ndarray,
        right_hand_joints: np.ndarray,
        qpos: np.ndarray | None,
        qpos_target: np.ndarray | None = None,
        wbc_action: np.ndarray | None = None,
        body_dq: np.ndarray | None = None,
        qpos_state_timestamp: float = float("nan"),
        feedback_index: int = -1,
        feedback_sample_monotonic_ns: int = -1,
    ) -> None:
        """Record one action actually sent, not merely predicted."""
        self._check_writer()
        token = np.asarray(motion_token, dtype=np.float32).reshape(-1)
        left = np.asarray(left_hand_joints, dtype=np.float32).reshape(-1)
        right = np.asarray(right_hand_joints, dtype=np.float32).reshape(-1)
        if token.shape != (64,):
            raise ValueError(f"motion_token must be (64,), got {token.shape}")
        if left.shape != (7,) or right.shape != (7,):
            raise ValueError(f"hand joints must be (7,), got {left.shape} and {right.shape}")

        qpos_valid = qpos is not None
        qpos_array = (
            np.asarray(qpos, dtype=np.float32).reshape(-1)
            if qpos_valid
            else np.full(43, np.nan, dtype=np.float32)
        )
        if qpos_array.shape != (43,):
            raise ValueError(f"qpos must be (43,), got {qpos_array.shape}")

        def optional_vector(value: np.ndarray | None, size: int, name: str) -> np.ndarray:
            if value is None:
                return np.full(size, np.nan, dtype=np.float32)
            array = np.asarray(value, dtype=np.float32).reshape(-1)
            if array.shape != (size,):
                raise ValueError(f"{name} must be ({size},), got {array.shape}")
            return array.copy()

        record = ExecutedAction(
            wall_time_ns=time.time_ns(),
            monotonic_time_ns=time.monotonic_ns(),
            publish_sequence=self._publish_sequence,
            protocol_frame_index=int(protocol_frame_index),
            inference_id=int(inference_id),
            chunk_index=int(chunk_index),
            source=str(source),
            motion_token=token.copy(),
            left_hand_joints=left.copy(),
            right_hand_joints=right.copy(),
            qpos=qpos_array.copy(),
            qpos_target=optional_vector(qpos_target, 43, "qpos_target"),
            wbc_action=optional_vector(wbc_action, 43, "wbc_action"),
            body_dq=optional_vector(body_dq, 29, "body_dq"),
            qpos_valid=qpos_valid,
            qpos_state_timestamp=float(qpos_state_timestamp),
            feedback_index=int(feedback_index),
            feedback_sample_monotonic_ns=int(feedback_sample_monotonic_ns),
        )
        self._publish_sequence += 1
        self._execution_buffer.append(record)
        self._counts["executed"] += 1
        if len(self._execution_buffer) >= self._execution_batch_size:
            self._flush_execution_buffer()

    def record_event(self, event: str, metadata: dict | None = None) -> None:
        """Record an operator/control lifecycle event on the same timebase."""
        self._enqueue(
            (
                "event",
                {
                    "event": str(event),
                    "wall_time_ns": time.time_ns(),
                    "monotonic_time_ns": time.monotonic_ns(),
                    **_json_safe(metadata or {}),
                },
            )
        )

    def _flush_execution_buffer(self) -> None:
        if not self._execution_buffer:
            return
        batch = self._execution_buffer
        self._execution_buffer = []
        part = self._execution_part
        self._execution_part += 1
        self._enqueue(("executed", part, batch))

    @staticmethod
    def _execution_arrays(batch: list[ExecutedAction]) -> dict[str, np.ndarray]:
        return {
            "wall_time_ns": np.asarray([r.wall_time_ns for r in batch], dtype=np.int64),
            "monotonic_time_ns": np.asarray(
                [r.monotonic_time_ns for r in batch], dtype=np.int64
            ),
            "publish_sequence": np.asarray(
                [r.publish_sequence for r in batch], dtype=np.int64
            ),
            "protocol_frame_index": np.asarray(
                [r.protocol_frame_index for r in batch], dtype=np.int64
            ),
            "inference_id": np.asarray([r.inference_id for r in batch], dtype=np.int64),
            "chunk_index": np.asarray([r.chunk_index for r in batch], dtype=np.int32),
            "source": np.asarray([r.source for r in batch], dtype=np.str_),
            "motion_token": np.stack([r.motion_token for r in batch]),
            "left_hand_joints": np.stack([r.left_hand_joints for r in batch]),
            "right_hand_joints": np.stack([r.right_hand_joints for r in batch]),
            "qpos": np.stack([r.qpos for r in batch]),
            "qpos_target": np.stack([r.qpos_target for r in batch]),
            "wbc_action": np.stack([r.wbc_action for r in batch]),
            "body_dq": np.stack([r.body_dq for r in batch]),
            "qpos_valid": np.asarray([r.qpos_valid for r in batch], dtype=np.bool_),
            "qpos_state_timestamp": np.asarray(
                [r.qpos_state_timestamp for r in batch], dtype=np.float64
            ),
            "feedback_index": np.asarray(
                [r.feedback_index for r in batch], dtype=np.int64
            ),
            "feedback_sample_monotonic_ns": np.asarray(
                [r.feedback_sample_monotonic_ns for r in batch], dtype=np.int64
            ),
        }

    def _append_index(self, filename: str, sha256: str, metadata: dict) -> None:
        row = {"file": filename, "sha256": sha256, **_json_safe(metadata)}
        with self._index_lock:
            with (self.run_dir / "index.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item[0] == "close":
                    return
                if item[0] == "inference":
                    _, inference_id, arrays, metadata = item
                    relative = Path("inference") / f"inference_{inference_id:06d}.npz"
                    digest = _write_npz_atomic(self.run_dir / relative, arrays, metadata)
                    self._append_index(
                        relative.as_posix(), digest, {"kind": "inference", **metadata}
                    )
                    self._counts["inference"] += 1
                elif item[0] == "executed":
                    _, part, batch = item
                    relative = Path("executed") / f"part_{part:06d}.npz"
                    arrays = self._execution_arrays(batch)
                    metadata = {
                        "kind": "executed_actions",
                        "part": int(part),
                        "count": len(batch),
                        "first_publish_sequence": int(batch[0].publish_sequence),
                        "last_publish_sequence": int(batch[-1].publish_sequence),
                    }
                    digest = _write_npz_atomic(self.run_dir / relative, arrays, metadata)
                    self._append_index(relative.as_posix(), digest, metadata)
                    self._counts["execution_parts"] += 1
                elif item[0] == "event":
                    _, event = item
                    with (self.run_dir / "events.jsonl").open(
                        "a", encoding="utf-8"
                    ) as stream:
                        stream.write(json.dumps(event, sort_keys=True) + "\n")
                        stream.flush()
        except BaseException as exc:  # surfaced synchronously by close/check
            self._writer_error = exc

    def close(self) -> None:
        if self._closed:
            return
        self._check_writer()
        self._flush_execution_buffer()
        self._enqueue(("close",))
        self._writer.join()
        if self._writer_error is not None:
            raise RuntimeError("deployment trace writer failed") from self._writer_error
        self._closed = True
        summary = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "closed_wall_time_ns": time.time_ns(),
            **self._counts,
        }
        (self.run_dir / "COMPLETE.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
