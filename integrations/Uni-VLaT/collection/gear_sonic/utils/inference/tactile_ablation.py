"""Pure NumPy tactile perturbations for deployment diagnostics.

The arm sensors arrive as raw channel order ``1..256``.  The model and the
2-D viewer both interpret them as a 16x16 grid in hardware order
``129..256, 1..128``.  Keeping this conversion in one module prevents an
offline ablation from silently testing a different layout than deployment.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


TACTILE_DEVICES = ("vest", "left_arm", "right_arm")
ARM_MODEL_ORDER = np.concatenate((np.arange(128, 256), np.arange(0, 128)))


def validate_tactile(tactile: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return independent ``uint8[256]`` copies for all three devices."""
    result: dict[str, np.ndarray] = {}
    for device in TACTILE_DEVICES:
        if device not in tactile:
            raise KeyError(f"missing tactile device: {device}")
        array = np.asarray(tactile[device])
        if array.shape != (256,):
            raise ValueError(f"{device} must have shape (256,), got {array.shape}")
        if array.dtype != np.uint8:
            raise TypeError(f"{device} must be uint8, got {array.dtype}")
        result[device] = array.copy()
    return result


def arm_raw_to_grid(raw: np.ndarray) -> np.ndarray:
    """Convert raw channel order into the model/viewer's 16x16 arm grid."""
    array = np.asarray(raw)
    if array.shape != (256,):
        raise ValueError(f"arm tactile must have shape (256,), got {array.shape}")
    return array[ARM_MODEL_ORDER].reshape(16, 16).copy()


def arm_grid_to_raw(grid: np.ndarray) -> np.ndarray:
    """Inverse of :func:`arm_raw_to_grid`, preserving the input dtype."""
    array = np.asarray(grid)
    if array.shape != (16, 16):
        raise ValueError(f"arm grid must have shape (16, 16), got {array.shape}")
    raw = np.empty(256, dtype=array.dtype)
    raw[ARM_MODEL_ORDER] = array.reshape(-1)
    return raw


def robust_baseline(frames: np.ndarray, quantile: float = 0.5) -> np.ndarray:
    """Per-taxel baseline from an explicitly selected no-contact frame window."""
    values = np.asarray(frames)
    if values.ndim != 2 or values.shape[1] != 256 or values.shape[0] == 0:
        raise ValueError(f"baseline frames must have shape (N, 256), got {values.shape}")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    return np.quantile(values.astype(np.float32), quantile, axis=0)


def subtract_baseline(
    raw: np.ndarray,
    baseline: np.ndarray,
    *,
    deadband: float = 2.0,
) -> np.ndarray:
    """Subtract residual per-taxel preload and suppress a small positive floor."""
    values = np.asarray(raw, dtype=np.float32)
    offsets = np.asarray(baseline, dtype=np.float32)
    if values.shape != (256,) or offsets.shape != (256,):
        raise ValueError("raw and baseline must both have shape (256,)")
    if not np.isfinite(deadband) or deadband < 0:
        raise ValueError("deadband must be finite and non-negative")
    corrected = values - offsets - float(deadband)
    return np.clip(np.rint(np.maximum(corrected, 0.0)), 0, 255).astype(np.uint8)


def axial_profile(
    grid: np.ndarray,
    top_k: int = 3,
    *,
    circular_axis: str = "cols",
) -> np.ndarray:
    """Circular-invariant profile that preserves the other 16-position axis.

    Returns ``[top-k mean per column, active fraction per column, global max,
    global active fraction]`` (34 values with the default 16-column grid).
    This is the proposed representation for a future retrained checkpoint;
    existing checkpoints still require their original raw 256 channels.
    """
    values = np.asarray(grid, dtype=np.float32)
    if values.shape != (16, 16):
        raise ValueError(f"grid must have shape (16, 16), got {values.shape}")
    if circular_axis not in ("rows", "cols"):
        raise ValueError("circular_axis must be 'rows' or 'cols'")
    if not 1 <= top_k <= 16:
        raise ValueError("top_k must be in [1, 16]")
    reduce_axis = 0 if circular_axis == "rows" else 1
    strongest = np.partition(values, 16 - top_k, axis=reduce_axis)
    strongest = (
        strongest[-top_k:, :]
        if reduce_axis == 0
        else strongest[:, -top_k:]
    )
    top_mean = strongest.mean(axis=reduce_axis)
    active_fraction = (values > 0).mean(axis=reduce_axis) * 255.0
    return np.concatenate(
        (top_mean, active_fraction, [values.max(), (values > 0).mean() * 255.0])
    ).astype(np.float32)


def _circular_centroid(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (16,) or values.sum() <= 0:
        raise ValueError("axis response must contain positive weight")
    phase = np.arange(16, dtype=np.float64) * (2.0 * np.pi / 16.0)
    vector = np.sum(values * np.exp(1j * phase))
    if abs(vector) <= 1e-12:
        return float(np.sum(values * np.arange(16)) / values.sum())
    return float((np.angle(vector) % (2.0 * np.pi)) * 16.0 / (2.0 * np.pi))


def _circular_distance(first: float, second: float) -> float:
    delta = abs(float(first) - float(second)) % 16.0
    return min(delta, 16.0 - delta)


def infer_arm_grid_axes(
    baseline_raw: np.ndarray,
    proximal_raw: np.ndarray,
    distal_raw: np.ndarray,
    side_a_raw: np.ndarray,
    side_b_raw: np.ndarray,
    *,
    deadband: float = 2.0,
) -> dict:
    """Infer axial/circular grid axes from four controlled right-sleeve presses.

    ``proximal`` and ``distal`` must be pressed along one circumferential line;
    ``side_a`` and ``side_b`` must be at one axial height on opposite sleeve
    sides. Inputs are median raw-channel samples from each held press.
    """
    baseline = np.asarray(baseline_raw, dtype=np.float32)

    def response(raw: np.ndarray) -> np.ndarray:
        values = np.asarray(raw, dtype=np.float32)
        if baseline.shape != (256,) or values.shape != (256,):
            raise ValueError("all calibration samples must have shape (256,)")
        corrected = np.maximum(values - baseline - float(deadband), 0.0)
        grid = arm_raw_to_grid(corrected)
        if grid.sum() <= 0:
            raise ValueError("controlled press has no response above baseline/deadband")
        return grid

    grids = {
        "proximal": response(proximal_raw),
        "distal": response(distal_raw),
        "side_a": response(side_a_raw),
        "side_b": response(side_b_raw),
    }
    centroids = {
        name: {
            "rows": _circular_centroid(grid.sum(axis=1)),
            "cols": _circular_centroid(grid.sum(axis=0)),
        }
        for name, grid in grids.items()
    }
    axial_pair = {
        axis: _circular_distance(centroids["proximal"][axis], centroids["distal"][axis])
        for axis in ("rows", "cols")
    }
    circular_pair = {
        axis: _circular_distance(centroids["side_a"][axis], centroids["side_b"][axis])
        for axis in ("rows", "cols")
    }
    scores = {
        axis: axial_pair[axis] - circular_pair[axis] for axis in ("rows", "cols")
    }
    axial_axis = max(scores, key=scores.get)
    circular_axis = "cols" if axial_axis == "rows" else "rows"
    confidence_margin = abs(scores["rows"] - scores["cols"])
    return {
        "axial_axis": axial_axis,
        "circular_axis": circular_axis,
        "confidence_margin_cells": float(confidence_margin),
        "centroids": centroids,
        "proximal_distal_displacement": axial_pair,
        "opposite_side_displacement": circular_pair,
        "response_energy": {name: float(grid.sum()) for name, grid in grids.items()},
        "response_peak": {name: float(grid.max()) for name, grid in grids.items()},
    }


def make_variants(
    tactile: Mapping[str, np.ndarray],
    *,
    vest_baseline: np.ndarray | None = None,
    right_baseline: np.ndarray | None = None,
    deadband: float = 2.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Construct the standard fixed-observation tactile ablation set."""
    raw = validate_tactile(tactile)

    def copied() -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in raw.items()}

    variants = {"raw": copied()}
    variants["zero_all"] = {
        device: np.zeros(256, dtype=np.uint8) for device in TACTILE_DEVICES
    }
    right_only = variants["zero_all"] | {"right_arm": raw["right_arm"].copy()}
    variants["right_only"] = right_only
    vest_right = variants["zero_all"] | {
        "vest": raw["vest"].copy(),
        "right_arm": raw["right_arm"].copy(),
    }
    variants["vest_right"] = vest_right

    right_grid = arm_raw_to_grid(raw["right_arm"])
    for shift in (1, 4, 8):
        variant = copied()
        variant["right_arm"] = arm_grid_to_raw(np.roll(right_grid, shift, axis=0))
        variants[f"right_row_roll_{shift}"] = variant
    for shift in (2, 4):
        variant = copied()
        variant["right_arm"] = arm_grid_to_raw(np.roll(right_grid, shift, axis=1))
        variants[f"right_col_roll_{shift}"] = variant

    transposed = copied()
    transposed["right_arm"] = arm_grid_to_raw(right_grid.T)
    variants["right_transpose_diagnostic"] = transposed

    if right_baseline is not None:
        denoised = {
            device: np.zeros(256, dtype=np.uint8) for device in TACTILE_DEVICES
        }
        denoised["right_arm"] = subtract_baseline(
            raw["right_arm"], right_baseline, deadband=deadband
        )
        variants["right_only_denoised"] = denoised
    if vest_baseline is not None and right_baseline is not None:
        denoised = {
            device: np.zeros(256, dtype=np.uint8) for device in TACTILE_DEVICES
        }
        denoised["vest"] = subtract_baseline(
            raw["vest"], vest_baseline, deadband=deadband
        )
        denoised["right_arm"] = subtract_baseline(
            raw["right_arm"], right_baseline, deadband=deadband
        )
        variants["vest_right_denoised"] = denoised
    return variants


def make_hug_variants(
    tactile: Mapping[str, np.ndarray],
    *,
    baselines: Mapping[str, np.ndarray] | None = None,
    deadband: float = 2.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Construct bilateral tactile perturbations for Hug diagnostics.

    The variants preserve the original 256-channel input contract of existing
    checkpoints.  Circular shifts diagnose dependence on sleeve orientation;
    they are not the reduced axial representation used by a future retrain.
    """
    raw = validate_tactile(tactile)

    def copied() -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in raw.items()}

    def selected(*devices: str) -> dict[str, np.ndarray]:
        keep = set(devices)
        return {
            device: raw[device].copy() if device in keep else np.zeros(256, dtype=np.uint8)
            for device in TACTILE_DEVICES
        }

    variants = {
        "raw": copied(),
        "zero_all": selected(),
        "vest_only": selected("vest"),
        "left_only": selected("left_arm"),
        "right_only": selected("right_arm"),
        "arms_only": selected("left_arm", "right_arm"),
        "vest_left": selected("vest", "left_arm"),
        "vest_right": selected("vest", "right_arm"),
    }

    for device in ("left_arm", "right_arm"):
        grid = arm_raw_to_grid(raw[device])
        for axis_name, axis in (("row", 0), ("col", 1)):
            for shift in (1, 4, 8):
                shifted = copied()
                shifted[device] = arm_grid_to_raw(np.roll(grid, shift, axis=axis))
                variants[f"{device}_{axis_name}_roll_{shift}"] = shifted

    swapped = copied()
    swapped["left_arm"] = raw["right_arm"].copy()
    swapped["right_arm"] = raw["left_arm"].copy()
    variants["swap_arms"] = swapped

    if baselines is not None:
        missing = set(TACTILE_DEVICES) - set(baselines)
        if missing:
            raise KeyError(f"missing tactile baselines: {sorted(missing)}")
        variants["denoised_all"] = {
            device: subtract_baseline(
                raw[device], np.asarray(baselines[device]), deadband=deadband
            )
            for device in TACTILE_DEVICES
        }
    return variants
