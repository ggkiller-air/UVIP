#!/usr/bin/env python3
"""Offline replay of action-chunk handoff and causal token stabilizers.

The script consumes only a completed deployment trace.  It reconstructs the
50 Hz token stream for alternate chunk-blend lengths, then applies optional
causal low-pass or bounded-delta filters.  It never opens robot sockets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.scripts.analyze_trace_tactile_counterfactual import load_records


POLICY_SOURCES = ("policy", "policy_chunk_blend")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--high-contact", type=float, default=1500.0)
    parser.add_argument("--low-contact", type=float, default=800.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_executed(trace: Path) -> dict[str, np.ndarray]:
    pieces: dict[str, list[np.ndarray]] = {}
    for path in sorted((trace / "executed").glob("part_*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            for key in payload.files:
                if key != "__metadata_json__":
                    pieces.setdefault(key, []).append(np.array(payload[key], copy=True))
    if not pieces:
        raise ValueError(f"no executed actions in {trace}")
    return {key: np.concatenate(value) for key, value in pieces.items()}


def load_activations(trace: Path) -> dict[int, dict]:
    result = {}
    for line in (trace / "events.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "chunk_activated":
            result[int(event["inference_id"])] = event
    return result


def motion_chunks(records: list[dict]) -> dict[int, np.ndarray]:
    result = {}
    for record in records:
        action = record["recorded_action"]
        token = action.get("motion_token", action.get("action.motion_token"))
        if token is None:
            continue
        array = np.asarray(token, dtype=np.float32)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.shape != (40, 64):
            raise ValueError(
                f"inference {record['inference_id']} token shape is {array.shape}"
            )
        result[record["inference_id"]] = array
    return result


def policy_mask(executed: dict[str, np.ndarray]) -> np.ndarray:
    return np.isin(executed["source"], POLICY_SOURCES)


def reconstruct_blend(
    executed: dict[str, np.ndarray],
    chunks: dict[int, np.ndarray],
    activations: dict[int, dict],
    frames: int,
) -> np.ndarray:
    if frames < 0:
        raise ValueError("blend frames must be non-negative")
    output = np.asarray(executed["motion_token"], dtype=np.float32).copy()
    mask = policy_mask(executed)
    active_id = None
    previous_id = -1
    previous_index = 0
    blend_step = 0
    for row in np.flatnonzero(mask):
        inference_id = int(executed["inference_id"][row])
        if inference_id != active_id:
            event = activations.get(inference_id)
            if event is None:
                raise KeyError(f"missing chunk activation for inference {inference_id}")
            active_id = inference_id
            previous_id = int(event.get("previous_inference_id", -1))
            previous_index = int(event.get("previous_chunk_index", 0))
            blend_step = 0
        current_index = int(executed["chunk_index"][row])
        current = chunks[inference_id][current_index]
        if frames and previous_id in chunks and blend_step < frames:
            prior = chunks[previous_id][min(previous_index + blend_step, 39)]
            weight = np.float32((blend_step + 1) / frames)
            output[row] = prior + weight * (current - prior)
            blend_step += 1
        else:
            output[row] = current
    return output


def segment_starts(executed: dict[str, np.ndarray], max_gap_sec: float = 0.1) -> np.ndarray:
    mask = policy_mask(executed)
    starts = np.ones(mask.shape, dtype=np.bool_)
    times = np.asarray(executed["monotonic_time_ns"], dtype=np.int64)
    for row in range(1, len(mask)):
        gap = (times[row] - times[row - 1]) * 1e-9
        starts[row] = not (mask[row] and mask[row - 1] and 0.0 <= gap <= max_gap_sec)
    return starts


def causal_ema(
    tokens: np.ndarray,
    executed: dict[str, np.ndarray],
    tau_sec: float,
) -> np.ndarray:
    if not math.isfinite(tau_sec) or tau_sec <= 0:
        raise ValueError("tau must be finite and positive")
    result = np.asarray(tokens, dtype=np.float32).copy()
    mask = policy_mask(executed)
    starts = segment_starts(executed)
    times = np.asarray(executed["monotonic_time_ns"], dtype=np.int64)
    state = None
    previous_time = 0
    for row in np.flatnonzero(mask):
        if starts[row] or state is None:
            state = result[row].astype(np.float64)
        else:
            dt = max((times[row] - previous_time) * 1e-9, 0.0)
            alpha = 1.0 - math.exp(-dt / tau_sec)
            state += alpha * (result[row] - state)
        result[row] = state.astype(np.float32)
        previous_time = times[row]
    return result


def rms_rows(value: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(value, dtype=np.float64), axis=-1))


def low_contact_limits(
    tokens: np.ndarray,
    executed: dict[str, np.ndarray],
    contact: np.ndarray,
    low_threshold: float,
) -> tuple[float, float]:
    mask = policy_mask(executed)
    starts = segment_starts(executed)
    step = np.diff(tokens, axis=0)
    valid_step = mask[1:] & mask[:-1] & ~starts[1:] & (contact[1:] < low_threshold) & (
        contact[:-1] < low_threshold
    )
    if np.count_nonzero(valid_step) < 10:
        raise ValueError("not enough low-contact actions to derive limits")
    step_rms = rms_rows(step[valid_step])
    acceleration = np.diff(tokens, n=2, axis=0)
    valid_acc = valid_step[1:] & valid_step[:-1]
    acceleration_rms = rms_rows(acceleration[valid_acc])
    return float(np.percentile(step_rms, 95)), float(np.percentile(acceleration_rms, 95))


def bounded_dynamics(
    tokens: np.ndarray,
    executed: dict[str, np.ndarray],
    max_step_rms: float,
    max_acceleration_rms: float,
) -> np.ndarray:
    result = np.asarray(tokens, dtype=np.float32).copy()
    mask = policy_mask(executed)
    starts = segment_starts(executed)
    previous = None
    previous_delta = None
    for row in np.flatnonzero(mask):
        target = result[row].astype(np.float64)
        if starts[row] or previous is None:
            filtered = target
            delta = np.zeros_like(filtered)
        else:
            delta = target - previous
            step_rms = float(rms_rows(delta[None])[0])
            if step_rms > max_step_rms:
                delta *= max_step_rms / step_rms
            if previous_delta is not None:
                acceleration = delta - previous_delta
                acceleration_rms = float(rms_rows(acceleration[None])[0])
                if acceleration_rms > max_acceleration_rms:
                    delta = previous_delta + acceleration * (
                        max_acceleration_rms / acceleration_rms
                    )
                # Acceleration limiting can increase velocity; enforce both.
                step_rms = float(rms_rows(delta[None])[0])
                if step_rms > max_step_rms:
                    delta *= max_step_rms / step_rms
            filtered = previous + delta
        result[row] = filtered.astype(np.float32)
        previous = filtered
        previous_delta = delta
    return result


def percentile_dict(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {key: float("nan") for key in ("p50", "p95", "p99")}
    p50, p95, p99 = np.percentile(values, (50, 95, 99))
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}


def metrics(
    candidate: np.ndarray,
    baseline: np.ndarray,
    executed: dict[str, np.ndarray],
    contact: np.ndarray,
    high_threshold: float,
    low_threshold: float,
) -> dict:
    mask = policy_mask(executed)
    starts = segment_starts(executed)
    step = rms_rows(np.diff(candidate, axis=0))
    acceleration = rms_rows(np.diff(candidate, n=2, axis=0))
    adjacent = mask[1:] & mask[:-1] & ~starts[1:]
    high_step = adjacent & (contact[1:] >= high_threshold) & (
        contact[:-1] >= high_threshold
    )
    low_step = adjacent & (contact[1:] < low_threshold) & (contact[:-1] < low_threshold)
    high_acc = high_step[1:] & high_step[:-1]
    low_acc = low_step[1:] & low_step[:-1]
    boundary = adjacent & (executed["inference_id"][1:] != executed["inference_id"][:-1])
    high_boundary = boundary & (contact[1:] >= high_threshold)
    deviation = rms_rows(candidate - baseline)
    return {
        "high_contact_step_rms": percentile_dict(step[high_step]),
        "high_contact_acceleration_rms": percentile_dict(acceleration[high_acc]),
        "high_contact_chunk_boundary_rms": percentile_dict(step[high_boundary]),
        "low_contact_step_rms": percentile_dict(step[low_step]),
        "low_contact_acceleration_rms": percentile_dict(acceleration[low_acc]),
        "deviation_from_deployed": {
            "all_policy_rms": float(np.sqrt(np.mean(np.square((candidate - baseline)[mask], dtype=np.float64)))),
            "high_contact_row_rms": percentile_dict(deviation[mask & (contact >= high_threshold)]),
            "low_contact_row_rms": percentile_dict(deviation[mask & (contact < low_threshold)]),
        },
        "counts": {
            "high_steps": int(np.count_nonzero(high_step)),
            "high_accelerations": int(np.count_nonzero(high_acc)),
            "high_boundaries": int(np.count_nonzero(high_boundary)),
            "low_steps": int(np.count_nonzero(low_step)),
        },
    }


def main() -> int:
    args = parse_args()
    trace = args.trace.expanduser().resolve()
    records = load_records(trace)
    executed = load_executed(trace)
    chunks = motion_chunks(records)
    activations = load_activations(trace)
    baseline = np.asarray(executed["motion_token"], dtype=np.float32)

    # Map the exact tactile packet used for each inference to its subsequently
    # executed 50 Hz rows.  Negative/non-policy ids remain NaN.
    contact_by_id = {record["inference_id"]: record["tactile_total"] for record in records}
    contact = np.asarray(
        [contact_by_id.get(int(value), np.nan) for value in executed["inference_id"]],
        dtype=np.float64,
    )

    blends = {frames: reconstruct_blend(executed, chunks, activations, frames) for frames in (0, 5, 10, 15)}
    mask = policy_mask(executed)
    reconstruction_error = float(np.max(np.abs(blends[5][mask] - baseline[mask])))
    if reconstruction_error > 1e-6:
        raise RuntimeError(
            f"5-frame trace reconstruction mismatch: max abs {reconstruction_error}"
        )

    max_step, max_acceleration = low_contact_limits(
        baseline, executed, contact, args.low_contact
    )
    candidates = {
        "deployed_blend5": baseline,
        "blend0": blends[0],
        "blend10": blends[10],
        "blend15": blends[15],
        "blend5_ema40ms": causal_ema(blends[5], executed, 0.04),
        "blend5_ema80ms": causal_ema(blends[5], executed, 0.08),
        "blend10_ema40ms": causal_ema(blends[10], executed, 0.04),
        "blend10_ema80ms": causal_ema(blends[10], executed, 0.08),
        "blend5_bounded": bounded_dynamics(
            blends[5], executed, max_step, max_acceleration
        ),
        "blend10_bounded": bounded_dynamics(
            blends[10], executed, max_step, max_acceleration
        ),
    }

    report = {
        "schema_version": 1,
        "safety": "offline-only; no robot sockets or action publishers are opened",
        "trace": str(trace),
        "policy_rows": int(np.count_nonzero(mask)),
        "reconstruction_max_abs_error": reconstruction_error,
        "contact_thresholds": {
            "high": args.high_contact,
            "low": args.low_contact,
        },
        "limits_derived_from_low_contact_p95": {
            "step_rms": max_step,
            "acceleration_rms": max_acceleration,
        },
        "metrics": {
            name: metrics(
                value,
                baseline,
                executed,
                contact,
                args.high_contact,
                args.low_contact,
            )
            for name, value in candidates.items()
        },
    }

    output = args.output
    if output is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output = REPO_ROOT / "outputs" / "tactile_sensitivity" / f"hug_action_stabilizers_{stamp}"
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output / "candidate_tokens.npz").open("wb") as stream:
        np.savez_compressed(
            stream,
            **{name: value[mask] for name, value in candidates.items()},
            inference_id=executed["inference_id"][mask],
            contact_total=contact[mask],
            monotonic_time_ns=executed["monotonic_time_ns"][mask],
        )

    baseline_metrics = report["metrics"]["deployed_blend5"]
    base_step = baseline_metrics["high_contact_step_rms"]["p95"]
    base_acc = baseline_metrics["high_contact_acceleration_rms"]["p95"]
    print(f"report: {output / 'report.json'}")
    print(f"reconstruction max abs error: {reconstruction_error:.3g}")
    print("candidate              high step p95   change    high accel p95  change   deviation")
    for name in candidates:
        value = report["metrics"][name]
        step = value["high_contact_step_rms"]["p95"]
        acceleration = value["high_contact_acceleration_rms"]["p95"]
        deviation = value["deviation_from_deployed"]["all_policy_rms"]
        print(
            f"{name:22s} {step:14.6f} {100*(step/base_step-1):7.1f}% "
            f"{acceleration:15.6f} {100*(acceleration/base_acc-1):7.1f}% "
            f"{deviation:11.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
