"""Small NPZ bridge between pandas/pyarrow and the Isaac Sim Python runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Episode:
    state: np.ndarray
    root_orientation: np.ndarray
    init_base_quat: np.ndarray
    vest: np.ndarray
    left_arm: np.ndarray
    right_arm: np.ndarray
    joint_names: tuple[str, ...]
    fps: float
    timestamps: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> "Episode":
        with np.load(path, allow_pickle=False) as data:
            state = np.asarray(data["state"], dtype=np.float32)
            frame_count = state.shape[0]
            zeros = np.zeros((frame_count, 256), dtype=np.uint8)
            identity = np.zeros((frame_count, 4), dtype=np.float32)
            identity[:, 0] = 1.0

            def tactile(name: str) -> np.ndarray:
                return np.asarray(data[name], dtype=np.uint8) if name in data else zeros.copy()

            result = cls(
                state=state,
                root_orientation=np.asarray(
                    data["root_orientation"] if "root_orientation" in data else identity,
                    dtype=np.float32,
                ),
                init_base_quat=np.asarray(
                    data["init_base_quat"] if "init_base_quat" in data else identity[0],
                    dtype=np.float32,
                ),
                vest=tactile("vest"),
                left_arm=tactile("left_arm"),
                right_arm=tactile("right_arm"),
                joint_names=tuple(str(value) for value in data["joint_names"].tolist()),
                fps=float(np.asarray(data["fps"]).reshape(-1)[0]),
                timestamps=np.asarray(data["timestamps"], dtype=np.float64),
            )
        if result.state.ndim != 2:
            raise ValueError("state must be [frames, joints]")
        if result.state.shape[1] != len(result.joint_names):
            raise ValueError("state width does not match joint_names")
        if result.root_orientation.shape != (result.state.shape[0], 4):
            raise ValueError("root_orientation must be [frames, 4]")
        if result.init_base_quat.shape != (4,):
            raise ValueError("init_base_quat must be [4]")
        for name in ("vest", "left_arm", "right_arm"):
            array = getattr(result, name)
            if array.shape != (result.state.shape[0], 256):
                raise ValueError(f"{name} must be [frames, 256], got {array.shape}")
        return result

    @property
    def frame_count(self) -> int:
        return int(self.state.shape[0])

    @property
    def global_vmax(self) -> int:
        return max(int(self.vest.max()), int(self.left_arm.max()), int(self.right_arm.max()), 1)

    @property
    def device_vmax(self) -> dict[str, int]:
        return {
            "vest": max(int(self.vest.max()), 1),
            "left_arm": max(int(self.left_arm.max()), 1),
            "right_arm": max(int(self.right_arm.max()), 1),
        }

    def tactile_frame(self, index: int) -> dict[str, np.ndarray]:
        return {
            "vest": self.vest[index],
            "left_arm": self.left_arm[index],
            "right_arm": self.right_arm[index],
        }
