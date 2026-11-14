"""Offline tactile-future predictability benchmark utilities.

Source datasets are read only.  Splits are made by episode so adjacent frames
from one demonstration can never leak between train, validation, and test.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from gear_sonic.tactile_3d.mapping import ARM_CHANNELS, VEST_REGIONS


TACTILE_COLUMNS = (
    "observation.tactile_vest",
    "observation.tactile_left_arm",
    "observation.tactile_right_arm",
)
STATE_COLUMN = "observation.state"
ACTION_COLUMN = "action.wbc"
VEST_INDEX = np.asarray(
    [channel - 1 for region in VEST_REGIONS for channel in region.channels],
    dtype=np.int64,
)
ARM_INDEX = np.asarray([channel - 1 for channel in ARM_CHANNELS], dtype=np.int64)


@dataclass(frozen=True)
class EpisodeArrays:
    index: int
    tactile: np.ndarray  # [F, 3, 256], uint8
    state: np.ndarray  # [F, 43], float32
    action: np.ndarray  # [F, 43], float32

    @property
    def frames(self) -> int:
        return int(self.tactile.shape[0])


@dataclass(frozen=True)
class WindowArrays:
    tactile_history: np.ndarray
    action_future: np.ndarray
    state_current: np.ndarray
    target_future: np.ndarray
    current_tactile: np.ndarray
    episode_index: np.ndarray
    frame_index: np.ndarray

    def __len__(self) -> int:
        return int(self.target_future.shape[0])


def episode_paths(dataset: Path) -> list[Path]:
    paths = sorted((dataset / "data" / "chunk-000").glob("episode_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no episode parquet files under {dataset}")
    return paths


def _list_column(table, name: str, dtype) -> np.ndarray:
    return np.asarray(table[name].combine_chunks().to_pylist(), dtype=dtype)


def load_episode(path: Path) -> EpisodeArrays:
    table = pq.read_table(path, columns=[*TACTILE_COLUMNS, STATE_COLUMN, ACTION_COLUMN])
    tactile = np.stack(
        [_list_column(table, column, np.uint8) for column in TACTILE_COLUMNS], axis=1
    )
    state = _list_column(table, STATE_COLUMN, np.float32)
    action = _list_column(table, ACTION_COLUMN, np.float32)
    if tactile.ndim != 3 or tactile.shape[1:] != (3, 256):
        raise ValueError(f"{path}: tactile shape {tactile.shape}, expected [F,3,256]")
    if state.shape != (len(tactile), 43) or action.shape != (len(tactile), 43):
        raise ValueError(
            f"{path}: state/action shapes {state.shape}/{action.shape}, expected [F,43]"
        )
    index = int(path.stem.rsplit("_", 1)[-1])
    return EpisodeArrays(index=index, tactile=tactile, state=state, action=action)


def split_episode_indices(
    indices: list[int],
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> dict[str, list[int]]:
    if len(indices) < 3:
        raise ValueError("at least three episodes are required")
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1:
        raise ValueError("split fractions must be in (0,1)")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be below 1")
    shuffled = sorted(int(index) for index in indices)
    random.Random(seed).shuffle(shuffled)
    train_end = max(1, int(len(shuffled) * train_fraction))
    val_end = max(train_end + 1, int(len(shuffled) * (train_fraction + val_fraction)))
    val_end = min(val_end, len(shuffled) - 1)
    result = {
        "train": sorted(shuffled[:train_end]),
        "val": sorted(shuffled[train_end:val_end]),
        "test": sorted(shuffled[val_end:]),
    }
    flattened = [item for values in result.values() for item in values]
    if sorted(flattened) != sorted(indices) or len(set(flattened)) != len(flattened):
        raise RuntimeError("episode split is not a disjoint partition")
    return result


def _deadband(values: np.ndarray, deadband: float) -> np.ndarray:
    return np.maximum(values.astype(np.float32) - float(deadband), 0.0) / 255.0


def _axial_arm(values: np.ndarray, top_k: int) -> np.ndarray:
    grid = values[:, ARM_INDEX].reshape(-1, 16, 16)
    strongest = np.partition(grid, 16 - top_k, axis=2)[:, :, -top_k:]
    top_mean = strongest.mean(axis=2)
    active = (grid > 0).mean(axis=2, dtype=np.float32)
    peak = grid.max(axis=(1, 2), keepdims=False)[:, None]
    active_global = (grid > 0).mean(axis=(1, 2), dtype=np.float32)[:, None]
    return np.concatenate((top_mean, active, peak, active_global), axis=1)


def tactile_features(
    tactile: np.ndarray,
    representation: str,
    *,
    deadband: float = 2.0,
    top_k: int = 3,
) -> np.ndarray:
    """Map raw ``[F,3,256]`` packets to exact, axial, or summary features."""
    values = np.asarray(tactile)
    if values.ndim != 3 or values.shape[1:] != (3, 256):
        raise ValueError(f"tactile must be [F,3,256], got {values.shape}")
    corrected = _deadband(values, deadband)
    vest = corrected[:, 0, VEST_INDEX]
    left = corrected[:, 1]
    right = corrected[:, 2]
    if representation == "exact":
        return np.concatenate(
            (vest, left[:, ARM_INDEX], right[:, ARM_INDEX]), axis=1
        ).astype(np.float32, copy=False)
    if representation == "axial":
        return np.concatenate(
            (vest, _axial_arm(left, top_k), _axial_arm(right, top_k)), axis=1
        ).astype(np.float32, copy=False)
    if representation == "summary":
        devices = (vest, left[:, ARM_INDEX], right[:, ARM_INDEX])
        summaries = [
            np.stack(
                (
                    device.max(axis=1),
                    device.mean(axis=1),
                    (device > 0).mean(axis=1, dtype=np.float32),
                ),
                axis=1,
            )
            for device in devices
        ]
        return np.concatenate(summaries, axis=1).astype(np.float32, copy=False)
    raise ValueError(f"unknown tactile representation: {representation}")


def build_windows(
    episodes: list[EpisodeArrays],
    representation: str,
    *,
    history: int = 4,
    horizon: int = 4,
    deadband: float = 2.0,
    top_k: int = 3,
) -> WindowArrays:
    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must be positive")
    fields: dict[str, list[np.ndarray]] = {
        "tactile_history": [],
        "action_future": [],
        "state_current": [],
        "target_future": [],
        "current_tactile": [],
        "episode_index": [],
        "frame_index": [],
    }
    for episode in episodes:
        features = tactile_features(
            episode.tactile, representation, deadband=deadband, top_k=top_k
        )
        current = np.arange(history - 1, episode.frames - horizon, dtype=np.int64)
        if current.size == 0:
            continue
        history_indices = [
            current - history + 1 + offset for offset in range(history)
        ]
        fields["tactile_history"].append(
            np.stack([features[index] for index in history_indices], axis=1)
        )
        fields["action_future"].append(
            np.stack([episode.action[current + offset] for offset in range(horizon)], axis=1)
        )
        fields["state_current"].append(episode.state[current])
        fields["target_future"].append(
            np.stack([features[current + 1 + offset] for offset in range(horizon)], axis=1)
        )
        fields["current_tactile"].append(features[current])
        fields["episode_index"].append(np.full(current.size, episode.index, dtype=np.int32))
        fields["frame_index"].append(current.astype(np.int32))
    if not fields["target_future"]:
        raise ValueError("no valid tactile windows")
    return WindowArrays(**{name: np.concatenate(chunks, axis=0) for name, chunks in fields.items()})


def fit_standardizer(episodes: list[EpisodeArrays], field: str) -> tuple[np.ndarray, np.ndarray]:
    arrays = [getattr(episode, field).astype(np.float64) for episode in episodes]
    merged = np.concatenate(arrays, axis=0)
    mean = merged.mean(axis=0).astype(np.float32)
    std = merged.std(axis=0).astype(np.float32)
    return mean, np.maximum(std, 1e-4)


def model_inputs(
    windows: WindowArrays,
    model_kind: str,
    *,
    action_stats: tuple[np.ndarray, np.ndarray],
    state_stats: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    parts = [windows.tactile_history.reshape(len(windows), -1)]
    if model_kind in {"action", "state_action", "multimodal"}:
        mean, std = action_stats
        normalized = (windows.action_future - mean[None, None]) / std[None, None]
        parts.append(normalized.reshape(len(windows), -1))
    if model_kind in {"state_action", "multimodal"}:
        mean, std = state_stats
        parts.append((windows.state_current - mean) / std)
    if model_kind not in {"tactile", "action", "state_action", "multimodal"}:
        raise ValueError(f"unknown model kind: {model_kind}")
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def persistence_prediction(windows: WindowArrays) -> np.ndarray:
    return np.repeat(
        windows.current_tactile[:, None, :], windows.target_future.shape[1], axis=1
    )


def _contact_states(values: np.ndarray, representation: str, threshold: float) -> np.ndarray:
    if representation == "exact":
        slices = (slice(0, 112), slice(112, 368), slice(368, 624))
        return np.stack(
            [values[..., region].max(axis=-1) > threshold for region in slices],
            axis=-1,
        )
    if representation == "axial":
        slices = (slice(0, 112), slice(112, 146), slice(146, 180))
        return np.stack(
            [values[..., region].max(axis=-1) > threshold for region in slices],
            axis=-1,
        )
    if representation == "summary":
        return values[..., [0, 3, 6]] > threshold
    raise ValueError(representation)


def prediction_metrics(
    prediction: np.ndarray,
    windows: WindowArrays,
    representation: str,
    *,
    contact_threshold: float = 5.0 / 255.0,
) -> dict[str, object]:
    target = windows.target_future.astype(np.float64)
    pred = np.clip(np.asarray(prediction, dtype=np.float64), 0.0, 1.0)
    if pred.shape != target.shape:
        raise ValueError(f"prediction shape {pred.shape} != target {target.shape}")
    error = pred - target
    result: dict[str, object] = {
        "mse": float(np.mean(error**2)),
        "mae": float(np.mean(np.abs(error))),
        "per_horizon_mse": [float(np.mean(error[:, step] ** 2)) for step in range(error.shape[1])],
        "episode_mse": {
            str(int(index)): float(
                np.mean(error[windows.episode_index == index] ** 2)
            )
            for index in np.unique(windows.episode_index)
        },
    }
    active = target > 0
    result["active_mse"] = float(np.mean(error[active] ** 2)) if active.any() else None
    truth_contact = _contact_states(target, representation, contact_threshold)
    pred_contact = _contact_states(pred, representation, contact_threshold)
    tp = int(np.logical_and(truth_contact, pred_contact).sum())
    fp = int(np.logical_and(~truth_contact, pred_contact).sum())
    fn = int(np.logical_and(truth_contact, ~pred_contact).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    result.update(
        {
            "contact_precision": precision,
            "contact_recall": recall,
            "contact_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }
    )
    return result
