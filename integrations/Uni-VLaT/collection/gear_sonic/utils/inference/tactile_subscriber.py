"""Latest-frame and source-time history subscriber for SONIC tactile data."""

from collections import deque
from collections.abc import Callable
import copy
import time

import msgpack
import numpy as np
import zmq

TACTILE_DEVICES = ("vest", "left_arm", "right_arm")
TACTILE_FRAME_DIM = 256


class TactileSubscriber:
    """Subscribe to tactile topics and expose one fresh frame per device."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5558,
        *,
        max_age_sec: float = 0.1,
        ema_tau_sec: float = 0.0,
        socket=None,
        context=None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_age_sec <= 0:
            raise ValueError("max_age_sec must be positive")
        if ema_tau_sec < 0:
            raise ValueError("ema_tau_sec must be non-negative")

        self.max_age_sec = float(max_age_sec)
        self.ema_tau_sec = float(ema_tau_sec)
        self._clock = clock
        self._latest: dict[str, tuple[float, np.ndarray, dict, int]] = {}
        self._history: dict[str, deque[tuple[float, np.ndarray, dict]]] = {
            device: deque(maxlen=4096) for device in TACTILE_DEVICES
        }
        self._history_status = ""
        self._receive_counts = {device: 0 for device in TACTILE_DEVICES}
        self._last_read_counts = {device: 0 for device in TACTILE_DEVICES}
        self._last_read_metadata: dict = {}
        self._ema_values: dict[str, np.ndarray] = {}
        self._ema_source_times: dict[str, float] = {}
        self._topic_to_device = {
            f"tactile.{device}".encode("utf-8"): device for device in TACTILE_DEVICES
        }

        self._owns_context = socket is None
        if socket is None:
            self._context = context or zmq.Context()
            self._socket = self._context.socket(zmq.SUB)
            # CONFLATE aborts libzmq for this multipart wire format. Drain the
            # queue on every read and retain only the newest frame per device.
            self._socket.setsockopt(zmq.RCVHWM, 1000)
            self._socket.setsockopt_string(zmq.SUBSCRIBE, "tactile")
            self._socket.connect(f"tcp://{host}:{port}")
        else:
            self._context = context
            self._socket = socket

    def _poll(self) -> None:
        received_parts: list[tuple[str, list[bytes]]] = []
        while True:
            try:
                parts = self._socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(parts) != 3:
                continue
            device = self._topic_to_device.get(parts[0])
            if device is not None:
                received_parts.append((device, parts))

        received_at = self._clock()
        for device, parts in received_parts:
            try:
                header = msgpack.unpackb(parts[1], raw=False)
            except Exception:
                continue
            if not isinstance(header, dict):
                continue
            payload = np.frombuffer(parts[2], dtype=np.uint8)
            if payload.shape != (TACTILE_FRAME_DIM,):
                continue
            filtered = self._filter(device, payload, header)
            try:
                source_time = float(header["host_time"])
            except (KeyError, TypeError, ValueError):
                source_time = float("nan")
            if np.isfinite(source_time):
                history = self._history[device]
                if history and source_time < history[-1][0]:
                    # A publisher restart changes its monotonic-clock epoch. Do
                    # not combine samples from the two epochs.
                    history.clear()
                history.append((source_time, filtered.copy(), dict(header)))
            self._receive_counts[device] += 1
            self._latest[device] = (
                received_at,
                filtered,
                dict(header),
                self._receive_counts[device],
            )

    def _filter(self, device: str, payload: np.ndarray, header: dict) -> np.ndarray:
        """Apply source-time EMA while draining every queued tactile sample."""
        if self.ema_tau_sec == 0:
            return payload.copy()

        value = payload.astype(np.float32)
        source_time = header.get("host_time")
        try:
            source_time = float(source_time)
        except (TypeError, ValueError):
            source_time = None

        previous = self._ema_values.get(device)
        previous_time = self._ema_source_times.get(device)
        if previous is None:
            filtered = value
        elif source_time is None or previous_time is None or source_time <= previous_time:
            filtered = value
        else:
            alpha = -np.expm1(-(source_time - previous_time) / self.ema_tau_sec)
            filtered = previous + alpha * (value - previous)

        self._ema_values[device] = filtered
        if source_time is not None:
            self._ema_source_times[device] = source_time
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    def read(self) -> dict[str, np.ndarray] | None:
        """Return all current device frames, or ``None`` until all are fresh."""
        self._poll()
        now = self._clock()
        if any(device not in self._latest for device in TACTILE_DEVICES):
            return None
        if any(now - self._latest[device][0] > self.max_age_sec for device in TACTILE_DEVICES):
            return None
        self._last_read_metadata = {
            "read_monotonic_sec": float(now),
            "ema_tau_sec": self.ema_tau_sec,
            "devices": {
                device: {
                    "received_monotonic_sec": float(self._latest[device][0]),
                    "age_sec": float(now - self._latest[device][0]),
                    "receive_count": int(self._latest[device][3]),
                    "is_new_since_previous_read": bool(
                        self._latest[device][3] != self._last_read_counts[device]
                    ),
                    "source_header": copy.deepcopy(self._latest[device][2]),
                }
                for device in TACTILE_DEVICES
            },
        }
        self._last_read_counts = {
            device: self._latest[device][3] for device in TACTILE_DEVICES
        }
        return {device: self._latest[device][1].copy() for device in TACTILE_DEVICES}

    def read_history(
        self,
        length: int,
        sample_period_sec: float,
    ) -> dict[str, np.ndarray] | None:
        """Return causal source frames sampled at the training cadence.

        The tactile publisher can run faster than the 50 Hz training dataset.
        Selecting by its ``host_time`` preserves the training-time temporal
        span, independent of the much slower policy-request cadence.
        """
        if length <= 0:
            raise ValueError("history length must be positive")
        if sample_period_sec <= 0:
            raise ValueError("history sample period must be positive")
        if length == 1:
            current = self.read()
            if current is not None:
                self._last_read_metadata["history"] = {
                    "length": 1,
                    "sample_period_sec": float(sample_period_sec),
                    "mode": "latest",
                }
            return current

        self._poll()
        now = self._clock()
        if any(device not in self._latest for device in TACTILE_DEVICES):
            self._history_status = "missing tactile streams"
            return None
        if any(now - self._latest[device][0] > self.max_age_sec for device in TACTILE_DEVICES):
            self._history_status = "stale tactile streams"
            return None

        selected: dict[str, np.ndarray] = {}
        history_meta: dict[str, dict] = {}
        for device in TACTILE_DEVICES:
            history = self._history[device]
            if not history:
                self._history_status = f"missing source timestamps: {device}"
                return None
            times = np.fromiter((item[0] for item in history), dtype=np.float64)
            latest_time = float(times[-1])
            targets = latest_time - sample_period_sec * np.arange(length - 1, -1, -1)
            indices = np.searchsorted(times, targets, side="right") - 1
            if np.any(indices < 0):
                available_span = latest_time - float(times[0])
                needed_span = sample_period_sec * (length - 1)
                self._history_status = (
                    f"warming tactile history: {device} "
                    f"{available_span:.3f}/{needed_span:.3f}s"
                )
                return None
            chosen_times = times[indices]
            selected[device] = np.stack(
                [history[int(index)][1] for index in indices], axis=0
            )
            history_meta[device] = {
                "target_source_times_sec": targets.tolist(),
                "selected_source_times_sec": chosen_times.tolist(),
                "selected_span_sec": float(chosen_times[-1] - chosen_times[0]),
            }

        self._history_status = ""
        self._last_read_metadata = {
            "read_monotonic_sec": float(now),
            "ema_tau_sec": self.ema_tau_sec,
            "history": {
                "length": int(length),
                "sample_period_sec": float(sample_period_sec),
                "mode": "publisher_source_time_causal",
                "devices": history_meta,
            },
            "devices": {
                device: {
                    "received_monotonic_sec": float(self._latest[device][0]),
                    "age_sec": float(now - self._latest[device][0]),
                    "receive_count": int(self._latest[device][3]),
                    "is_new_since_previous_read": bool(
                        self._latest[device][3] != self._last_read_counts[device]
                    ),
                    "source_header": copy.deepcopy(self._latest[device][2]),
                }
                for device in TACTILE_DEVICES
            },
        }
        self._last_read_counts = {
            device: self._latest[device][3] for device in TACTILE_DEVICES
        }
        return selected

    def trace_metadata(self) -> dict:
        """Return metadata for the last successful all-device read."""
        return copy.deepcopy(self._last_read_metadata)

    def status(self) -> str:
        """Describe missing or stale streams for operator-facing diagnostics."""
        if self._history_status:
            return self._history_status
        now = self._clock()
        missing = [device for device in TACTILE_DEVICES if device not in self._latest]
        if missing:
            return f"missing tactile streams: {', '.join(missing)}"
        stale = [
            device
            for device in TACTILE_DEVICES
            if now - self._latest[device][0] > self.max_age_sec
        ]
        if stale:
            return f"stale tactile streams: {', '.join(stale)}"
        return "ready"

    def close(self) -> None:
        self._socket.close(linger=0)
        if self._owns_context and self._context is not None:
            self._context.term()
