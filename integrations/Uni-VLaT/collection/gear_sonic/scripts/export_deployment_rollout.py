"""Export policy-input videos and tactile summaries from a deployment trace."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


CAMERA_PATHS = (
    "observation/video/ego_view_left",
    "observation/video/ego_view_right",
)
TACTILE_DEVICES = ("vest", "left_arm", "right_arm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: TRACE_DIR/rollout_export).",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iso_time(wall_time_ns: int) -> str:
    return datetime.fromtimestamp(wall_time_ns * 1e-9, tz=timezone.utc).isoformat()


def image_array(payload: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    image = payload[key]
    while image.ndim > 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"unexpected image shape for {key}: {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"unexpected image dtype for {key}: {image.dtype}")
    return image[:, :, :3]


def export_policy_videos(root: Path, output: Path, rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("deployment trace contains no inference rows")
    timestamps = np.asarray([row["request_wall_time_ns"] for row in rows], dtype=np.int64)
    if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("inference wall timestamps are not strictly increasing")
    duration_sec = (
        float(timestamps[-1] - timestamps[0]) * 1e-9 if timestamps.size > 1 else 0.0
    )
    fps = (len(rows) - 1) / duration_sec if duration_sec > 0 else 1.0
    fps = float(np.clip(fps, 0.1, 60.0))

    first_path = root / rows[0]["file"]
    with np.load(first_path, allow_pickle=False) as payload:
        mapping = rows[0]["observation"]["array_paths"]
        inverse = {logical: key for key, logical in mapping.items()}
        first_images = [image_array(payload, inverse[path]) for path in CAMERA_PATHS]
    height, width = first_images[0].shape[:2]
    if any(image.shape[:2] != (height, width) for image in first_images):
        raise ValueError("left/right camera resolutions differ")

    video_paths = [output / f"{path.rsplit('/', 1)[-1]}_policy_input.mp4" for path in CAMERA_PATHS]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = [cv2.VideoWriter(str(path), fourcc, fps, (width, height)) for path in video_paths]
    if not all(writer.isOpened() for writer in writers):
        for writer in writers:
            writer.release()
        raise RuntimeError("failed to open one or more video writers")

    csv_path = output / "inference_timestamps.csv"
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            table = csv.writer(stream)
            table.writerow(
                (
                    "video_frame",
                    "inference_id",
                    "wall_time_ns",
                    "wall_time_utc",
                    "elapsed_sec",
                    "inference_latency_sec",
                    "policy_paused",
                    "accepted_for_control",
                    "source_file",
                )
            )
            for index, row in enumerate(rows):
                path = root / row["file"]
                if sha256_file(path) != row["sha256"]:
                    raise ValueError(f"inference SHA-256 mismatch: {path}")
                mapping = row["observation"]["array_paths"]
                inverse = {logical: key for key, logical in mapping.items()}
                with np.load(path, allow_pickle=False) as payload:
                    images = [image_array(payload, inverse[name]) for name in CAMERA_PATHS]
                for writer, image in zip(writers, images, strict=True):
                    if image.shape[:2] != (height, width):
                        raise ValueError(f"camera resolution changed in {path}")
                    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                wall_time_ns = int(row["request_wall_time_ns"])
                table.writerow(
                    (
                        index,
                        row["inference_id"],
                        wall_time_ns,
                        iso_time(wall_time_ns),
                        (wall_time_ns - int(timestamps[0])) * 1e-9,
                        row["inference_latency_sec"],
                        bool(row["policy_paused_at_trigger"]),
                        bool(row["accepted_for_control"]),
                        row["file"],
                    )
                )
                if (index + 1) % 250 == 0 or index + 1 == len(rows):
                    print(f"video frames: {index + 1}/{len(rows)}", flush=True)
    finally:
        for writer in writers:
            writer.release()

    return {
        "frames": len(rows),
        "resolution": [width, height],
        "average_timeline_fps": fps,
        "timeline_duration_sec": duration_sec,
        "video_timebase_note": (
            "One recorded policy-input image per video frame; constant FPS preserves "
            "the total first-to-last inference duration, while exact per-frame times are "
            "stored in inference_timestamps.csv."
        ),
        "videos": [path.name for path in video_paths],
        "timestamps": csv_path.name,
    }


def export_tactile_summary(root: Path, output: Path) -> dict | None:
    tactile_root = root / "tactile_50hz"
    if not tactile_root.is_dir():
        return None
    manifest = json.loads((tactile_root / "manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((tactile_root / "COMPLETE.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (tactile_root / "index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    timeline_path = output / "tactile_timeline.csv"
    total = 0
    valid_total = 0
    first_ns: int | None = None
    last_ns: int | None = None
    first_valid_ns: int | None = None
    last_valid_ns: int | None = None
    stats = {
        device: {"sum": 0, "nonzero": 0, "max": 0}
        for device in TACTILE_DEVICES
    }
    with timeline_path.open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(
            (
                "sample",
                "wall_time_ns",
                "wall_time_utc",
                "elapsed_sec",
                "valid",
                "vest_sum",
                "vest_max",
                "vest_nonzero",
                "left_arm_sum",
                "left_arm_max",
                "left_arm_nonzero",
                "right_arm_sum",
                "right_arm_max",
                "right_arm_nonzero",
            )
        )
        for part_index, row in enumerate(rows):
            path = tactile_root / row["file"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"tactile SHA-256 mismatch: {path}")
            with np.load(path, allow_pickle=False) as payload:
                wall = payload["wall_time_ns"]
                valid = payload["valid"]
                values = {device: payload[device] for device in TACTILE_DEVICES}
                count = len(wall)
                if count != int(row["samples"]) or valid.shape != (count,):
                    raise ValueError(f"tactile part count mismatch: {path}")
                invalid_array = any(
                    array.shape != (count, 256) or array.dtype != np.uint8
                    for array in values.values()
                )
                if invalid_array:
                    raise ValueError(f"tactile array schema mismatch: {path}")
                if first_ns is None and count:
                    first_ns = int(wall[0])
                if count:
                    last_ns = int(wall[-1])
                valid_indices = np.flatnonzero(valid)
                if valid_indices.size:
                    if first_valid_ns is None:
                        first_valid_ns = int(wall[valid_indices[0]])
                    last_valid_ns = int(wall[valid_indices[-1]])
                for local in range(count):
                    wall_ns = int(wall[local])
                    device_values = [values[device][local] for device in TACTILE_DEVICES]
                    table.writerow(
                        (
                            total + local,
                            wall_ns,
                            iso_time(wall_ns),
                            0.0 if first_ns is None else (wall_ns - first_ns) * 1e-9,
                            bool(valid[local]),
                            *(
                                item
                                for array in device_values
                                for item in (
                                    int(array.sum()),
                                    int(array.max()),
                                    int(np.count_nonzero(array)),
                                )
                            ),
                        )
                    )
                for device, array in values.items():
                    selected = array[valid]
                    if selected.size:
                        stats[device]["sum"] += int(selected.astype(np.uint64).sum())
                        stats[device]["nonzero"] += int(np.count_nonzero(selected))
                        stats[device]["max"] = max(stats[device]["max"], int(selected.max()))
                total += count
                valid_total += int(valid.sum())
            if (part_index + 1) % 50 == 0 or part_index + 1 == len(rows):
                print(f"tactile parts: {part_index + 1}/{len(rows)}", flush=True)

    if total != int(complete["samples"]) or valid_total != int(complete["valid_samples"]):
        raise ValueError("tactile COMPLETE totals do not match indexed parts")
    duration_sec = (
        (last_ns - first_ns) * 1e-9
        if first_ns is not None and last_ns is not None and total > 1
        else 0.0
    )
    valid_span_sec = (
        (last_valid_ns - first_valid_ns) * 1e-9
        if first_valid_ns is not None and last_valid_ns is not None and valid_total > 1
        else 0.0
    )
    for device in TACTILE_DEVICES:
        denominator = valid_total * 256
        stats[device]["mean_raw_valid"] = (
            stats[device]["sum"] / denominator if denominator else 0.0
        )
        stats[device]["nonzero_fraction_valid"] = (
            stats[device]["nonzero"] / denominator if denominator else 0.0
        )
    return {
        "manifest": manifest,
        "parts": len(rows),
        "samples": total,
        "valid_samples": valid_total,
        "valid_fraction": valid_total / total if total else 0.0,
        "duration_sec": duration_sec,
        "effective_sample_rate_hz": (total - 1) / duration_sec if duration_sec > 0 else 0.0,
        "valid_first_to_last_span_sec": valid_span_sec,
        "statistics_on_valid_samples": stats,
        "timeline": timeline_path.name,
        "semantics_note": (
            "Publisher-calibrated tactile was recorded for diagnosis only. This NOTAC "
            "policy did not receive tactile. Invalid samples contain zero placeholders and "
            "are excluded from device statistics."
        ),
    }


def main() -> int:
    args = parse_args()
    root = args.trace_dir.expanduser().resolve()
    output = (
        args.output_dir.expanduser().absolute()
        if args.output_dir is not None
        else root / "rollout_export"
    )
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (root / "index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    inference_rows = [row for row in rows if row.get("kind") == "inference"]
    videos = export_policy_videos(root, output, inference_rows)
    tactile = export_tactile_summary(root, output)
    summary = {
        "trace": str(root),
        "trace_complete": (root / "COMPLETE.json").is_file(),
        "label": manifest.get("label"),
        "checkpoint": manifest.get("checkpoint"),
        "prompt": manifest.get("prompt"),
        "policy_uses_tactile": bool(manifest.get("use_tactile")),
        "policy_input_videos": videos,
        "independent_tactile_sidecar": tactile,
    }
    (output / "rollout_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"export complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
