#!/usr/bin/env python3
"""Audit every episode of SONIC tactile training datasets without modifying them."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from JuQiao.jq_tactile_skin.mappings import REGIONS


TACTILE_COLUMNS = {
    "vest": "observation.tactile_vest",
    "left_arm": "observation.tactile_left_arm",
    "right_arm": "observation.tactile_right_arm",
}
VECTOR_COLUMNS = ("observation.state", "action.wbc")
ARM_ORDER = np.asarray(list(range(128, 256)) + list(range(0, 128)))
VEST_REGIONS = {region.key: np.asarray(region.indices, dtype=np.int64) - 1 for region in REGIONS}


def list_array(table, name: str, width: int) -> np.ndarray:
    array = table[name].combine_chunks()
    offsets = np.asarray(array.offsets)
    lengths = np.diff(offsets)
    if lengths.shape != (len(array),) or np.any(lengths != width):
        raise ValueError(f"{name}: expected every row to have width {width}")
    values = np.asarray(array.values)
    return values.reshape(len(array), width)


def longest_true_run(mask: np.ndarray) -> int:
    if not mask.size or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return int(np.max(edges[1::2] - edges[::2]))


def histogram_percentile(hist: np.ndarray, q: float) -> float:
    total = int(hist.sum())
    if total == 0:
        return 0.0
    target = max(1, math.ceil(q * total))
    return float(np.searchsorted(np.cumsum(hist), target))


def update_hist(hist: np.ndarray, values: np.ndarray) -> None:
    hist += np.bincount(values.reshape(-1), minlength=256)


def arm_spatial_metrics(values: np.ndarray, deadband: int) -> dict[str, float | int]:
    grid = values[:, ARM_ORDER].reshape(-1, 16, 16).astype(np.float32)
    weights = np.maximum(grid - float(deadband), 0.0)
    totals = weights.sum(axis=(1, 2))
    active = totals > 0
    if not np.any(active):
        return {
            "contact_frames": 0,
            "axial_centroid_mean": 0.0,
            "axial_centroid_std": 0.0,
            "axial_centroid_range": 0.0,
            "circular_centroid_std": 0.0,
            "dominant_axial_bin": -1,
        }
    selected = weights[active]
    selected_totals = totals[active]
    rows = np.arange(16, dtype=np.float32)
    cols = np.arange(16, dtype=np.float32)
    row_energy = selected.sum(axis=2)
    col_energy = selected.sum(axis=1)
    row_centroid = (row_energy * rows).sum(axis=1) / selected_totals
    col_centroid = (col_energy * cols).sum(axis=1) / selected_totals
    aggregate_rows = row_energy.sum(axis=0)
    return {
        "contact_frames": int(active.sum()),
        "axial_centroid_mean": float(row_centroid.mean()),
        "axial_centroid_std": float(row_centroid.std()),
        "axial_centroid_range": float(row_centroid.max() - row_centroid.min()),
        "circular_centroid_std": float(col_centroid.std()),
        "dominant_axial_bin": int(np.argmax(aggregate_rows)),
    }


def vector_metrics(values: np.ndarray) -> dict[str, float | bool]:
    finite = bool(np.isfinite(values).all())
    if len(values) < 2 or not finite:
        return {"finite": finite, "step_l2_p95": 0.0, "step_l2_p99": 0.0, "step_l2_max": 0.0}
    delta = np.diff(values.astype(np.float64), axis=0)
    norm = np.linalg.norm(delta, axis=1)
    return {
        "finite": finite,
        "step_l2_p95": float(np.quantile(norm, 0.95)),
        "step_l2_p99": float(np.quantile(norm, 0.99)),
        "step_l2_max": float(norm.max(initial=0.0)),
    }


def source_files(root: Path) -> list[Path]:
    files = sorted(root.glob("data/**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet episodes under {root}")
    return files


def audit_dataset(root: Path, deadband: int) -> tuple[dict, list[dict]]:
    info = json.loads((root / "meta/info.json").read_text())
    episodes_meta = [
        json.loads(line)
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    files = source_files(root)
    device_hist = {name: np.zeros(256, dtype=np.int64) for name in TACTILE_COLUMNS}
    region_hist = {name: np.zeros(256, dtype=np.int64) for name in VEST_REGIONS}
    records: list[dict] = []
    errors: list[str] = []

    for ordinal, path in enumerate(files):
        table = pq.read_table(path, columns=[*TACTILE_COLUMNS.values(), *VECTOR_COLUMNS, "frame_index", "timestamp", "episode_index"])
        frames = len(table)
        frame_index = np.asarray(table["frame_index"].combine_chunks())
        timestamp = np.asarray(table["timestamp"].combine_chunks())
        episode_index_col = np.asarray(table["episode_index"].combine_chunks())
        episode_index = int(episode_index_col[0]) if frames else ordinal
        record: dict[str, object] = {
            "dataset": root.name,
            "episode_index": episode_index,
            "file": str(path),
            "frames": frames,
            "duration_sec": float(timestamp[-1] - timestamp[0]) if frames > 1 else 0.0,
            "frame_index_contiguous": bool(np.array_equal(frame_index, np.arange(frames))),
            "timestamp_monotonic": bool(np.all(np.diff(timestamp) > 0)) if frames > 1 else True,
        }
        for device, column in TACTILE_COLUMNS.items():
            try:
                values = list_array(table, column, 256).astype(np.uint8, copy=False)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
                continue
            update_hist(device_hist[device], values)
            frame_max = values.max(axis=1) if frames else np.zeros(0, dtype=np.uint8)
            quiet = frame_max <= deadband
            same = np.zeros(frames, dtype=bool)
            if frames > 1:
                same[1:] = np.all(values[1:] == values[:-1], axis=1)
            prefix = f"{device}_"
            record[prefix + "all_zero"] = bool(values.max(initial=0) == 0)
            record[prefix + "quiet_frame_fraction"] = float(quiet.mean()) if frames else 1.0
            record[prefix + "active_value_fraction"] = float((values > deadband).mean()) if frames else 0.0
            record[prefix + "max"] = int(values.max(initial=0))
            record[prefix + "longest_quiet_run"] = longest_true_run(quiet)
            record[prefix + "longest_repeat_run"] = longest_true_run(same)
            if device.endswith("arm"):
                for key, value in arm_spatial_metrics(values, deadband).items():
                    record[prefix + key] = value
            if device == "vest":
                for region, indices in VEST_REGIONS.items():
                    region_values = values[:, indices]
                    update_hist(region_hist[region], region_values)
                    record[f"vest_{region}_active_fraction"] = float((region_values > deadband).mean())
                    record[f"vest_{region}_max"] = int(region_values.max(initial=0))
        for column in VECTOR_COLUMNS:
            try:
                width = len(table[column][0].as_py()) if frames else 0
                metrics = vector_metrics(list_array(table, column, width))
                safe = column.replace(".", "_")
                for key, value in metrics.items():
                    record[f"{safe}_{key}"] = value
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        records.append(record)

    summary = {
        "dataset": root.name,
        "root": str(root.resolve()),
        "episodes": len(files),
        "metadata_episodes": len(episodes_meta),
        "frames": int(sum(int(row["frames"]) for row in records)),
        "metadata_frames": int(info.get("total_frames", -1)),
        "fps": info.get("fps"),
        "tasks": [
            json.loads(line).get("task")
            for line in (root / "meta/tasks.jsonl").read_text().splitlines()
            if line.strip()
        ],
        "deadband": deadband,
        "errors": errors,
        "device_p995": {name: histogram_percentile(hist, 0.995) for name, hist in device_hist.items()},
        "region_p995": {name: histogram_percentile(hist, 0.995) for name, hist in region_hist.items()},
        "all_zero_episodes": {
            name: [int(row["episode_index"]) for row in records if row.get(f"{name}_all_zero")]
            for name in TACTILE_COLUMNS
        },
        "quiet_episode_counts": {
            name: sum(float(row.get(f"{name}_quiet_frame_fraction", 1.0)) >= 0.99 for row in records)
            for name in TACTILE_COLUMNS
        },
        "nonfinite_state_episodes": [
            int(row["episode_index"]) for row in records if not row.get("observation_state_finite", False)
        ],
        "nonfinite_action_episodes": [
            int(row["episode_index"]) for row in records if not row.get("action_wbc_finite", False)
        ],
    }
    return summary, records


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--deadband", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/tactile_dataset_audit"))
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.output_root / stamp
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    all_rows = []
    for dataset in args.datasets:
        print(f"[audit] {dataset}", flush=True)
        summary, rows = audit_dataset(dataset, args.deadband)
        summaries.append(summary)
        all_rows.extend(rows)
        write_csv(out / f"{dataset.name}_episodes.csv", rows)
        print(
            f"[done] {dataset.name}: episodes={summary['episodes']} frames={summary['frames']} "
            f"all_zero={summary['all_zero_episodes']}",
            flush=True,
        )
    (out / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")
    write_csv(out / "all_episodes.csv", all_rows)
    print(f"REPORT_DIR={out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
