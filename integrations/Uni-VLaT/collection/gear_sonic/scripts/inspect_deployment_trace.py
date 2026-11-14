"""Verify and summarize one lossless SONIC deployment trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optionally write the computed jitter/chunk-boundary metrics as JSON.",
    )
    return parser.parse_args()


def distribution(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "count": int(values.size),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def rms_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.sqrt(np.mean(np.square(values), axis=1))


def feedback_timestamps(
    state_timestamp: np.ndarray,
    sample_monotonic_ns: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Choose a usable timebase for unique robot-state feedback samples.

    Some C++ builds expose a constant ``ros_timestamp`` in the debug message.
    The trace still records the local monotonic receive time for every sample,
    which is the appropriate fallback for velocity/acceleration diagnostics.
    """
    state = np.asarray(state_timestamp, dtype=np.float64)
    monotonic = np.asarray(sample_monotonic_ns, dtype=np.float64) * 1e-9
    if state.shape != monotonic.shape:
        raise ValueError("feedback timestamp arrays must have matching shapes")
    if state.size >= 2:
        state_dt = np.diff(state)
        if np.isfinite(state).all() and np.all(state_dt > 1e-6):
            return state, "state_timestamp"
    if monotonic.size >= 2:
        monotonic_dt = np.diff(monotonic)
        if np.isfinite(monotonic).all() and np.all(monotonic_dt > 1e-6):
            return monotonic, "sample_monotonic"
    return state, "unusable"


def policy_source_mask(source: np.ndarray) -> np.ndarray:
    """Select direct and blended policy frames, excluding setup/ramp frames."""
    values = np.asarray(source).astype(str)
    return np.char.startswith(values, "policy")


def step_metrics(values: np.ndarray, boundary: np.ndarray) -> dict[str, dict]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        empty = distribution(np.empty(0))
        return {"all": empty, "within_chunk": empty, "chunk_boundary": empty}
    delta = rms_rows(np.diff(values, axis=0))
    valid = np.isfinite(delta)
    boundary = np.asarray(boundary, dtype=np.bool_)
    if boundary.shape != delta.shape:
        raise ValueError("boundary mask must have one entry per adjacent sample pair")
    return {
        "all": distribution(delta[valid]),
        "within_chunk": distribution(delta[valid & ~boundary]),
        "chunk_boundary": distribution(delta[valid & boundary]),
    }


def print_distribution(label: str, stats: dict) -> None:
    if stats["count"] == 0:
        print(f"  {label}: no samples")
        return
    print(
        f"  {label}: n={stats['count']} p50={stats['p50']:.6f} "
        f"p95={stats['p95']:.6f} max={stats['max']:.6f}"
    )


def main() -> int:
    args = parse_args()
    root = args.trace_dir.expanduser().resolve()
    manifest_path = root / "manifest.json"
    index_path = root / "index.jsonl"
    if not manifest_path.is_file() or not index_path.is_file():
        raise SystemExit(f"not a deployment trace: {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    inference_rows = [row for row in rows if row["kind"] == "inference"]
    execution_rows = [row for row in rows if row["kind"] == "executed_actions"]

    for row in rows:
        path = (root / row["file"]).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise SystemExit(f"trace index escapes root: {row['file']}") from exc
        actual = sha256_file(path)
        if actual != row["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {path}")

    executed = 0
    qpos_valid = 0
    sources: dict[str, int] = {}
    publish_sequences: list[np.ndarray] = []
    executed_arrays: dict[str, list[np.ndarray]] = {}
    for row in execution_rows:
        with np.load(root / row["file"], allow_pickle=False) as payload:
            count = int(payload["publish_sequence"].shape[0])
            executed += count
            qpos_valid += int(payload["qpos_valid"].sum())
            publish_sequences.append(payload["publish_sequence"].copy())
            for key in (
                "inference_id",
                "source",
                "motion_token",
                "qpos",
                "qpos_target",
                "wbc_action",
                "body_dq",
                "qpos_valid",
                "qpos_state_timestamp",
                "feedback_index",
                "feedback_sample_monotonic_ns",
            ):
                if key in payload:
                    executed_arrays.setdefault(key, []).append(payload[key].copy())
            unique, counts = np.unique(payload["source"], return_counts=True)
            for source, count_for_source in zip(unique.tolist(), counts.tolist(), strict=True):
                sources[str(source)] = sources.get(str(source), 0) + int(count_for_source)

    if publish_sequences:
        sequence = np.concatenate(publish_sequences)
        expected = np.arange(sequence.size, dtype=np.int64)
        if not np.array_equal(sequence, expected):
            raise SystemExit("executed publish_sequence has a gap or reordering")

    accepted = sum(bool(row.get("accepted_for_control")) for row in inference_rows)
    complete = (root / "COMPLETE.json").is_file()
    analysis: dict[str, object] = {}
    if executed_arrays:
        merged = {
            key: np.concatenate(parts, axis=0)
            for key, parts in executed_arrays.items()
        }
        policy = policy_source_mask(merged["source"])
        policy_ids = merged["inference_id"][policy]
        boundary = policy_ids[1:] != policy_ids[:-1]
        for key in ("motion_token", "qpos_target", "wbc_action"):
            if key in merged:
                analysis[f"{key}_step_rms"] = step_metrics(merged[key][policy], boundary)

        feedback = (
            policy
            & merged["qpos_valid"].astype(bool)
            & np.isfinite(merged["qpos"]).all(axis=1)
            & (merged["feedback_index"] >= 0)
        )
        feedback_rows = np.flatnonzero(feedback)
        if feedback_rows.size:
            _, first = np.unique(merged["feedback_index"][feedback_rows], return_index=True)
            unique_rows = feedback_rows[np.sort(first)]
            qpos = merged["qpos"][unique_rows]
            timestamp, time_source = feedback_timestamps(
                merged["qpos_state_timestamp"][unique_rows],
                merged["feedback_sample_monotonic_ns"][unique_rows],
            )
            analysis["feedback_time_source"] = time_source
            dt = np.diff(timestamp)
            valid_dt = np.isfinite(dt) & (dt > 1e-6)
            velocity = np.full((max(0, len(qpos) - 1), qpos.shape[1]), np.nan)
            velocity[valid_dt] = np.diff(qpos, axis=0)[valid_dt] / dt[valid_dt, None]
            analysis["measured_qpos_velocity_rms"] = distribution(rms_rows(velocity))
            if len(velocity) >= 2:
                accel_dt = (dt[1:] + dt[:-1]) * 0.5
                valid_accel_dt = np.isfinite(accel_dt) & (accel_dt > 1e-6)
                acceleration = np.full(
                    (len(velocity) - 1, velocity.shape[1]), np.nan
                )
                finite_velocity = np.isfinite(velocity[1:]).all(axis=1) & np.isfinite(
                    velocity[:-1]
                ).all(axis=1)
                valid_acceleration = valid_accel_dt & finite_velocity
                acceleration[valid_acceleration] = (
                    np.diff(velocity, axis=0)[valid_acceleration]
                    / accel_dt[valid_acceleration, None]
                )
                analysis["measured_qpos_acceleration_rms"] = distribution(
                    rms_rows(acceleration)
                )

        tracking = (
            policy
            & merged["qpos_valid"].astype(bool)
            & np.isfinite(merged["qpos"]).all(axis=1)
            & np.isfinite(merged["qpos_target"]).all(axis=1)
        )
        analysis["qpos_target_tracking_error_rms"] = distribution(
            rms_rows(merged["qpos_target"][tracking] - merged["qpos"][tracking])
        )
        if "body_dq" in merged:
            analysis["reported_body_dq_rms"] = distribution(
                rms_rows(merged["body_dq"][policy])
            )
    print(f"trace: {root}")
    print(f"label: {manifest.get('label', '')}")
    print(f"checkpoint: {manifest.get('checkpoint', '')}")
    print(f"tactile: {manifest.get('use_tactile')}")
    print(f"complete: {complete}")
    print(f"inference chunks: {len(inference_rows)} ({accepted} accepted)")
    print(f"executed actions: {executed} sources={sources}")
    print(f"qpos feedback coverage: {qpos_valid}/{executed}")
    print(f"indexed files verified: {len(rows)}/{len(rows)}")
    if analysis:
        print("jitter/action metrics (RMS over joints or token dimensions):")
        for key, value in analysis.items():
            if key == "feedback_time_source":
                print(f" {key}: {value}")
                continue
            if isinstance(value, dict) and "all" in value:
                print(f" {key}:")
                for split in ("within_chunk", "chunk_boundary", "all"):
                    print_distribution(split, value[split])
            else:
                print_distribution(key, value)
    if args.json_out:
        destination = args.json_out.expanduser().absolute()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    "trace": str(root),
                    "complete": complete,
                    "inference_chunks": len(inference_rows),
                    "accepted_chunks": accepted,
                    "executed_actions": executed,
                    "metrics": analysis,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"analysis JSON: {destination}")
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
