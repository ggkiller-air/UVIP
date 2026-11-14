#!/usr/bin/env python3
"""Offline tactile counterfactuals on an exact deployment trace.

This program only loads a policy checkpoint and trace files.  It never opens
the robot network, publishes a motion token, or starts the C++ controller.
For every selected real observation it keeps camera/state/language fixed and
changes only the three tactile arrays.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


TACTILE_DEVICES = ("vest", "left_arm", "right_arm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--contact-threshold", type=float, default=1500.0)
    parser.add_argument("--min-segment", type=int, default=3)
    parser.add_argument("--max-observations", type=int, default=20)
    parser.add_argument("--smooth-tau-sec", type=float, default=0.25)
    parser.add_argument("--median-window", type=int, default=5)
    parser.add_argument("--seeds", default="260831,260832,260833")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def set_nested(root: dict, path: str, value: Any, prefix: str) -> None:
    parts = path.split("/")
    if not parts or parts[0] != prefix:
        raise ValueError(f"expected {prefix}/ path, got {path}")
    target = root
    for part in parts[1:-1]:
        target = target.setdefault(part, {})
    if len(parts) == 1:
        raise ValueError(f"cannot assign root path: {path}")
    target[parts[-1]] = value


def restore_tree(payload, metadata: dict, prefix: str) -> dict:
    result: dict[str, Any] = {}
    for key, path in metadata.get("array_paths", {}).items():
        if key not in payload:
            raise KeyError(f"{key} missing from trace payload")
        set_nested(result, path, np.array(payload[key], copy=True), prefix)
    for path, value in metadata.get("scalars", {}).items():
        set_nested(result, path, value, prefix)
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trace_hashes(trace: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    for line in (trace / "index.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "inference":
            expected[row["file"]] = row["sha256"]
    return expected


def load_records(trace: Path) -> list[dict]:
    if not (trace / "COMPLETE.json").is_file():
        raise ValueError(f"trace is not complete: {trace}")
    expected_hashes = trace_hashes(trace)
    records = []
    for path in sorted((trace / "inference").glob("inference_*.npz")):
        relative = path.relative_to(trace).as_posix()
        expected = expected_hashes.get(relative)
        if expected is None or sha256_file(path) != expected:
            raise ValueError(f"trace hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["__metadata_json__"].item()))
            observation = restore_tree(
                payload, metadata["observation"], prefix="observation"
            )
            action = restore_tree(payload, metadata["action"], prefix="action")
        # snapshot_tree intentionally serializes nested language strings as a
        # pickle-free Unicode ndarray.  Gr00tPolicy's public observation
        # contract expects the original nested Python list.
        for key, value in observation.get("language", {}).items():
            if isinstance(value, np.ndarray):
                observation["language"][key] = value.tolist()
        tactile = {
            device: np.asarray(observation["tactile"][device]).reshape(256).copy()
            for device in TACTILE_DEVICES
        }
        if any(value.dtype != np.uint8 for value in tactile.values()):
            raise TypeError(f"trace tactile must be uint8: {path}")
        records.append(
            {
                "path": path,
                "metadata": metadata,
                "observation": observation,
                "recorded_action": action,
                "tactile": tactile,
                "inference_id": int(metadata["inference_id"]),
                "time_ns": int(metadata["request_monotonic_time_ns"]),
                "tactile_total": int(sum(value.sum() for value in tactile.values())),
            }
        )
    if not records:
        raise ValueError(f"no inference records in {trace}")
    return records


def contiguous_segments(indices: list[int], min_length: int) -> list[list[int]]:
    segments: list[list[int]] = []
    current: list[int] = []
    for index in indices:
        if current and index != current[-1] + 1:
            if len(current) >= min_length:
                segments.append(current)
            current = []
        current.append(index)
    if len(current) >= min_length:
        segments.append(current)
    return segments


def causal_ema(records: list[dict], tau_sec: float) -> list[dict[str, np.ndarray]]:
    if not math.isfinite(tau_sec) or tau_sec <= 0:
        raise ValueError("smooth tau must be finite and positive")
    state = {device: records[0]["tactile"][device].astype(np.float64) for device in TACTILE_DEVICES}
    output = [{device: np.rint(value).astype(np.uint8) for device, value in state.items()}]
    previous_time = records[0]["time_ns"]
    for record in records[1:]:
        dt = max((record["time_ns"] - previous_time) * 1e-9, 0.0)
        alpha = 1.0 - math.exp(-dt / tau_sec)
        for device in TACTILE_DEVICES:
            sample = record["tactile"][device].astype(np.float64)
            state[device] += alpha * (sample - state[device])
        output.append(
            {
                device: np.clip(np.rint(value), 0, 255).astype(np.uint8)
                for device, value in state.items()
            }
        )
        previous_time = record["time_ns"]
    return output


def causal_median(records: list[dict], window: int) -> list[dict[str, np.ndarray]]:
    if window <= 0:
        raise ValueError("median window must be positive")
    output = []
    for index in range(len(records)):
        start = max(0, index - window + 1)
        output.append(
            {
                device: np.median(
                    np.stack(
                        [row["tactile"][device] for row in records[start : index + 1]]
                    ),
                    axis=0,
                ).astype(np.uint8)
                for device in TACTILE_DEVICES
            }
        )
    return output


def segment_medians(records: list[dict], segments: list[list[int]]) -> dict[int, dict[str, np.ndarray]]:
    result = {}
    for segment in segments:
        median = {
            device: np.median(
                np.stack([records[index]["tactile"][device] for index in segment]),
                axis=0,
            ).astype(np.uint8)
            for device in TACTILE_DEVICES
        }
        for index in segment:
            result[index] = median
    return result


def fixed_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_motion_token(action: dict) -> np.ndarray:
    for key in ("motion_token", "action.motion_token"):
        if key in action:
            value = np.asarray(action[key], dtype=np.float32)
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.shape == (40, 64):
                return value
    raise ValueError(
        f"policy output has no (40,64) motion token: "
        f"{ {key: np.asarray(value).shape for key, value in action.items()} }"
    )


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def summarize_effect(raw: np.ndarray, changed: np.ndarray) -> dict:
    # Arrays are [observation, seed, horizon, token].  Pairing by observation
    # and seed removes flow-matching randomness from the counterfactual delta.
    delta = changed - raw
    raw_seed_noise = raw - raw.mean(axis=1, keepdims=True)
    effect = rms(delta)
    noise = rms(raw_seed_noise)
    return {
        "paired_effect_rms": effect,
        "raw_sampling_rms": noise,
        "effect_over_sampling": effect / max(noise, 1e-12),
        "first_step_effect_rms": rms(delta[:, :, 0]),
        "max_abs_effect": float(np.max(np.abs(delta))),
    }


def summarize_temporal(values: np.ndarray, segments: list[list[int]], selected: list[int]) -> dict:
    # Average over seeds, then compare consecutive observations within each
    # true high-contact segment.  Selected indices remain in trace order.
    mean = values.mean(axis=1)
    position = {record_index: offset for offset, record_index in enumerate(selected)}
    first_step = []
    full_chunk = []
    within_step = []
    within_curve = []
    for chunk in mean:
        within_step.append(rms(np.diff(chunk, axis=0)))
        within_curve.append(rms(np.diff(chunk, n=2, axis=0)))
    for segment in segments:
        kept = [position[index] for index in segment if index in position]
        for previous, current in zip(kept, kept[1:]):
            first_step.append(rms(mean[current, 0] - mean[previous, 0]))
            full_chunk.append(rms(mean[current] - mean[previous]))
    return {
        "consecutive_first_step_rms": float(np.mean(first_step)),
        "consecutive_full_chunk_rms": float(np.mean(full_chunk)),
        "within_chunk_step_rms": float(np.mean(within_step)),
        "within_chunk_curvature_rms": float(np.mean(within_curve)),
        "consecutive_pairs": len(first_step),
    }


def main() -> int:
    args = parse_args()
    trace = args.trace.expanduser().resolve()
    manifest = json.loads((trace / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else Path(manifest["checkpoint"]).expanduser().resolve()
    )
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    if args.max_observations <= 0:
        raise SystemExit("--max-observations must be positive")

    records = load_records(trace)
    high = [
        index
        for index, record in enumerate(records)
        if record["tactile_total"] >= args.contact_threshold
    ]
    segments = contiguous_segments(high, args.min_segment)
    selected = [index for segment in segments for index in segment]
    if len(selected) > args.max_observations:
        # Evenly sample without crossing or inventing data.
        offsets = np.linspace(0, len(selected) - 1, args.max_observations)
        selected = sorted({selected[int(round(offset))] for offset in offsets})
    if not selected:
        raise SystemExit(
            f"no >= {args.contact_threshold:g} tactile segment of length "
            f"{args.min_segment} in trace"
        )

    ema = causal_ema(records, args.smooth_tau_sec)
    median = causal_median(records, args.median_window)
    medians = segment_medians(records, segments)
    zeros = {device: np.zeros(256, dtype=np.uint8) for device in TACTILE_DEVICES}
    variants = ("raw", "ema", "median", "contact_median", "zero_all")

    from gr00t.policy.gr00t_policy import Gr00tPolicy

    load_start = time.monotonic()
    policy = Gr00tPolicy(
        embodiment_tag="unitree_g1_sonic",
        model_path=str(checkpoint),
        device=args.device,
        strict=True,
    )
    load_seconds = time.monotonic() - load_start
    if not policy.requires_tactile:
        raise SystemExit("checkpoint does not require tactile input")

    outputs = {
        name: np.empty((len(selected), len(seeds), 40, 64), dtype=np.float32)
        for name in variants
    }
    inference_seconds = {name: [] for name in variants}
    for output_index, record_index in enumerate(selected):
        record = records[record_index]
        tactile_variants = {
            "raw": record["tactile"],
            "ema": ema[record_index],
            "median": median[record_index],
            "contact_median": medians[record_index],
            "zero_all": zeros,
        }
        for seed_index, seed in enumerate(seeds):
            for name in variants:
                request = copy.deepcopy(record["observation"])
                request["tactile"] = {
                    device: tactile_variants[name][device][None, None].copy()
                    for device in TACTILE_DEVICES
                }
                policy.reset()
                fixed_seed(seed)
                start = time.monotonic()
                action, _info = policy.get_action(request)
                inference_seconds[name].append(time.monotonic() - start)
                outputs[name][output_index, seed_index] = extract_motion_token(action)

    raw = outputs["raw"]
    report = {
        "schema_version": 1,
        "safety": "offline-only; no robot sockets or action publishers are opened",
        "trace": str(trace),
        "checkpoint": str(checkpoint),
        "trace_manifest": manifest,
        "trace_inference_records": len(records),
        "trace_files_sha256_verified": len(records),
        "contact_threshold": args.contact_threshold,
        "segments": [
            {
                "first_inference_id": records[segment[0]]["inference_id"],
                "last_inference_id": records[segment[-1]]["inference_id"],
                "count": len(segment),
            }
            for segment in segments
        ],
        "selected_inference_ids": [records[index]["inference_id"] for index in selected],
        "selected_tactile_totals": [records[index]["tactile_total"] for index in selected],
        "seeds": seeds,
        "policy_load_seconds": load_seconds,
        "variants": {
            "raw": "exact tactile packet saved in the real deployment trace (already EMA tau=0.08s)",
            "ema": f"additional causal EMA tau={args.smooth_tau_sec:g}s over trace packets",
            "median": f"causal per-taxel median over {args.median_window} inference packets",
            "contact_median": "constant per-taxel median inside each high-contact segment",
            "zero_all": "all three tactile devices set to zero",
        },
        "metrics": {},
    }
    for name, values in outputs.items():
        report["metrics"][name] = {
            "inference_seconds_mean": float(np.mean(inference_seconds[name])),
            "temporal": summarize_temporal(values, segments, selected),
            "effect_vs_raw": (
                summarize_effect(raw, values) if name != "raw" else None
            ),
        }

    output = args.output
    if output is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output = (
            REPO_ROOT
            / "outputs"
            / "tactile_sensitivity"
            / f"hug_trace_counterfactual_{stamp}"
        )
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output / "motion_tokens.npz").open("wb") as stream:
        np.savez_compressed(
            stream,
            **outputs,
            inference_ids=np.asarray(report["selected_inference_ids"], dtype=np.int64),
            seeds=np.asarray(seeds, dtype=np.int64),
        )

    print(f"report: {output / 'report.json'}")
    print("variant          effect/noise  temporal first-step  temporal full-chunk")
    for name in variants:
        metrics = report["metrics"][name]
        effect = metrics["effect_vs_raw"]
        ratio = 0.0 if effect is None else effect["effect_over_sampling"]
        temporal = metrics["temporal"]
        print(
            f"{name:16s} {ratio:12.3f} "
            f"{temporal['consecutive_first_step_rms']:20.6f} "
            f"{temporal['consecutive_full_chunk_rms']:19.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
