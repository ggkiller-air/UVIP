#!/usr/bin/env python3
"""Hold one recorded observation fixed and perturb only tactile input.

The script talks to an already-running GR00T PolicyServer.  It never publishes
robot actions and never modifies the source dataset.  Every policy request is
preceded by ``reset()`` so tactile history from one variant cannot leak into
the next.  Repeated requests estimate flow-matching sampling variability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
from gear_sonic.utils.inference.deployment_trace import snapshot_tree
from gear_sonic.utils.inference.tactile_ablation import (
    TACTILE_DEVICES,
    make_hug_variants,
    make_variants,
    robust_baseline,
)
from gear_sonic.utils.inference.vla_utils import prepare_observation_for_eval


DEFAULT_PROMPT = (
    "Use your forearm to sweep all objects across the blue divider from one "
    "side of the table to the other."
)
PARQUET_FIELDS = (
    "observation.state",
    "observation.projected_gravity",
    "observation.tactile_vest",
    "observation.tactile_left_arm",
    "observation.tactile_right_arm",
    "timestamp",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/desk_sweep_merged_clean"))
    parser.add_argument("--episode", type=int, default=38)
    parser.add_argument("--frame", type=int, default=500)
    parser.add_argument(
        "--prompt",
        default=None,
        help="Task prompt; defaults to the dataset's single meta/tasks.jsonl entry.",
    )
    parser.add_argument(
        "--variant-set",
        choices=("auto", "sweep", "hug"),
        default="auto",
    )
    parser.add_argument(
        "--variants",
        default=None,
        help="Optional comma-separated subset; raw is always included.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5550)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--baseline-start",
        type=int,
        default=0,
        help="First frame of an operator-verified no-contact baseline window.",
    )
    parser.add_argument("--baseline-frames", type=int, default=50)
    parser.add_argument("--deadband", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def arrow_list_column(table, name: str, dtype) -> np.ndarray:
    column = table[name].combine_chunks()
    return np.asarray(column.to_pylist(), dtype=dtype)


def read_video_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_index}: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def source_paths(dataset: Path, episode: int) -> tuple[Path, Path, Path]:
    name = f"episode_{episode:06d}"
    parquet = dataset / "data" / "chunk-000" / f"{name}.parquet"
    video_root = dataset / "videos" / "chunk-000"
    left = video_root / "observation.images.ego_view_left" / f"{name}.mp4"
    right = video_root / "observation.images.ego_view_right" / f"{name}.mp4"
    for path in (parquet, left, right):
        if not path.is_file():
            raise FileNotFoundError(path)
    return parquet, left, right


def dataset_prompt(dataset: Path) -> str:
    tasks_path = dataset / "meta" / "tasks.jsonl"
    tasks = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(tasks) != 1 or not isinstance(tasks[0].get("task"), str):
        raise ValueError(f"expected one task in {tasks_path}, got {len(tasks)}")
    return tasks[0]["task"]


def build_observation(
    table,
    frame_index: int,
    left_video: Path,
    right_video: Path,
    prompt: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    q = np.asarray(table["observation.state"][frame_index].as_py(), dtype=np.float32)
    gravity = np.asarray(
        table["observation.projected_gravity"][frame_index].as_py(), dtype=np.float32
    )
    tactile = {
        device: np.asarray(table[f"observation.tactile_{device}"][frame_index].as_py(), dtype=np.uint8)
        for device in ("vest", "left_arm", "right_arm")
    }
    observation = {
        "video": {
            "ego_view_left": read_video_frame(left_video, frame_index)[None, None],
            "ego_view_right": read_video_frame(right_video, frame_index)[None, None],
        },
        "state": {},
        "language": {"annotation.human.task_description": [[prompt]]},
        "q": q[None, None],
        "timestamps": float(table["timestamp"][frame_index].as_py()),
        "tactile": {key: value[None, None] for key, value in tactile.items()},
    }
    robot_model = instantiate_g1_robot_model(waist_location="lower_and_upper_body")
    prepare_observation_for_eval(robot_model, observation)
    observation["state"]["projected_gravity"] = gravity[None, None]
    return observation, tactile


def hash_non_tactile_observation(observation: dict) -> str:
    without_tactile = {key: value for key, value in observation.items() if key != "tactile"}
    arrays, metadata = snapshot_tree(without_tactile, prefix="observation")
    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    )
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def numeric_action(action: dict) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for key, value in action.items():
        array = np.asarray(value)
        if array.dtype.kind not in "iufb":
            continue
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        result[key] = np.asarray(array, dtype=np.float32)
    return result


def safe_key(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def action_metrics(
    raw_runs: list[dict[str, np.ndarray]],
    variant_runs: list[dict[str, np.ndarray]],
) -> dict:
    result: dict[str, dict] = {}
    common = sorted(set.intersection(*(set(run) for run in raw_runs + variant_runs)))
    for field in common:
        raw = np.stack([run[field] for run in raw_runs])
        variant = np.stack([run[field] for run in variant_runs])
        if raw.shape[1:] != variant.shape[1:]:
            continue
        raw_mean = raw.mean(axis=0)
        variant_mean = variant.mean(axis=0)
        raw_sampling_rms = rms(raw - raw_mean)
        variant_sampling_rms = rms(variant - variant_mean)
        effect_rms = rms(variant_mean - raw_mean)
        field_result = {
            "shape": list(raw.shape[1:]),
            "raw_sampling_rms": raw_sampling_rms,
            "variant_sampling_rms": variant_sampling_rms,
            "mean_effect_rms": effect_rms,
            "effect_over_raw_sampling": effect_rms / max(raw_sampling_rms, 1e-8),
        }
        if raw_mean.ndim == 2 and raw_mean.shape[0] > 1:
            field_result["raw_chunk_step_rms"] = rms(np.diff(raw_mean, axis=0))
            field_result["variant_chunk_step_rms"] = rms(np.diff(variant_mean, axis=0))
            field_result["first_step_effect_rms"] = rms(variant_mean[0] - raw_mean[0])
        result[field] = field_result
    return result


def main() -> int:
    args = parse_args()
    if args.repeats < 2:
        raise SystemExit("--repeats must be at least 2 to estimate diffusion variability")
    if args.baseline_frames <= 0:
        raise SystemExit("--baseline-frames must be positive")

    dataset = args.dataset.expanduser().resolve()
    parquet, left_video, right_video = source_paths(dataset, args.episode)
    table = pq.read_table(parquet, columns=list(PARQUET_FIELDS))
    frame_count = table.num_rows
    if not 0 <= args.frame < frame_count:
        raise SystemExit(f"--frame must be in [0, {frame_count})")
    baseline_end = args.baseline_start + args.baseline_frames
    if not 0 <= args.baseline_start < baseline_end <= frame_count:
        raise SystemExit(f"baseline window must be inside [0, {frame_count})")

    prompt = args.prompt or dataset_prompt(dataset)
    observation, tactile = build_observation(
        table, args.frame, left_video, right_video, prompt
    )
    tactile_frames = {
        device: arrow_list_column(
            table, f"observation.tactile_{device}", np.uint8
        )
        for device in TACTILE_DEVICES
    }
    baselines = {
        device: robust_baseline(frames[args.baseline_start:baseline_end])
        for device, frames in tactile_frames.items()
    }
    variant_set = args.variant_set
    if variant_set == "auto":
        variant_set = "hug" if "hug" in dataset.name.lower() else "sweep"
    if variant_set == "hug":
        variants = make_hug_variants(
            tactile, baselines=baselines, deadband=args.deadband
        )
    else:
        variants = make_variants(
            tactile,
            vest_baseline=baselines["vest"],
            right_baseline=baselines["right_arm"],
            deadband=args.deadband,
        )
    if args.variants:
        requested = [name.strip() for name in args.variants.split(",") if name.strip()]
        unknown = sorted(set(requested) - set(variants))
        if unknown:
            raise SystemExit(
                f"unknown variants {unknown}; available: {', '.join(variants)}"
            )
        selected = list(dict.fromkeys(["raw", *requested]))
        variants = {name: variants[name] for name in selected}

    output = args.output
    if output is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output = REPO_ROOT / "outputs" / "tactile_sensitivity" / f"episode_{args.episode:06d}_frame_{args.frame:06d}_{stamp}"
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)

    from gr00t.policy.server_client import PolicyClient

    client = PolicyClient(
        host=args.host, port=args.port, timeout_ms=args.timeout_ms, strict=False
    )
    if not client.ping():
        raise SystemExit(f"PolicyServer not reachable at {args.host}:{args.port}")
    deployment = client.get_deployment_metadata()
    if deployment and deployment.get("requires_tactile") is False:
        raise SystemExit("running checkpoint declares requires_tactile=False")

    non_tactile_hash = hash_non_tactile_observation(observation)
    runs: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in variants}
    raw_npz: dict[str, np.ndarray] = {}
    timings: dict[str, list[float]] = {name: [] for name in variants}

    # Interleave variants across repeats so slow thermal/drift effects do not
    # systematically favor one condition.  Policy reset isolates history.
    for repeat in range(args.repeats):
        for variant_name, variant_tactile in variants.items():
            request = dict(observation)
            request["tactile"] = {
                key: value[None, None].copy() for key, value in variant_tactile.items()
            }
            if hash_non_tactile_observation(request) != non_tactile_hash:
                raise RuntimeError("non-tactile observation changed between variants")
            client.reset()
            start = time.monotonic()
            action, _info = client.get_action(request)
            timings[variant_name].append(time.monotonic() - start)
            numeric = numeric_action(action)
            runs[variant_name].append(numeric)
            for field, array in numeric.items():
                raw_npz[f"{safe_key(variant_name)}__r{repeat}__{safe_key(field)}"] = array

    raw_runs = runs["raw"]
    report = {
        "schema_version": 1,
        "dataset": str(dataset),
        "source_parquet": str(parquet),
        "episode": args.episode,
        "frame": args.frame,
        "frame_count": frame_count,
        "prompt": prompt,
        "variant_set": variant_set,
        "baseline_window": [args.baseline_start, baseline_end],
        "baseline_warning": "The selected window must be manually verified as no-contact.",
        "deadband": args.deadband,
        "repeats": args.repeats,
        "policy_endpoint": f"tcp://{args.host}:{args.port}",
        "deployment_metadata": deployment,
        "non_tactile_observation_sha256": non_tactile_hash,
        "temporal_policy_protocol": "reset before every request; current tactile repeats across history",
        "variants": {},
        "comparisons": {},
    }
    for name, variant in variants.items():
        report["variants"][name] = {
            "inference_seconds": timings[name],
            "tactile_nonzero": {
                key: int(np.count_nonzero(value)) for key, value in variant.items()
            },
            "tactile_max": {key: int(value.max()) for key, value in variant.items()},
            "action_metrics_vs_raw": action_metrics(raw_runs, runs[name]),
        }
    comparisons = (
        (
            ("left_given_vest_right", "vest_right", "raw"),
            ("right_given_vest_left", "vest_left", "raw"),
            ("vest_given_arms", "arms_only", "raw"),
            ("bilateral_preprocessing", "raw", "denoised_all"),
            ("left_right_identity", "raw", "swap_arms"),
        )
        if variant_set == "hug"
        else (
            ("independent_left_sleeve", "vest_right", "raw"),
            ("vest_given_right", "right_only", "vest_right"),
            ("vest_right_preprocessing", "vest_right", "vest_right_denoised"),
        )
    )
    for label, reference, changed in comparisons:
        if reference in runs and changed in runs:
            report["comparisons"][label] = {
                "reference": reference,
                "changed": changed,
                "action_metrics": action_metrics(runs[reference], runs[changed]),
            }

    with (output / "actions.npz").open("wb") as stream:
        np.savez(stream, **raw_npz)
    for device, baseline in baselines.items():
        np.save(
            output / f"{device}_baseline.npy",
            baseline.astype(np.float32),
            allow_pickle=False,
        )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    motion_keys = ("action.motion_token", "motion_token")
    print(f"report: {output / 'report.json'}")
    print(f"fixed non-tactile observation: {non_tactile_hash}")
    print("variant                              effect/noise   effect RMS")
    for name in variants:
        metrics = report["variants"][name]["action_metrics_vs_raw"]
        motion = next((metrics[key] for key in motion_keys if key in metrics), None)
        if motion is not None:
            print(
                f"{name:36s} {motion['effect_over_raw_sampling']:11.3f} "
                f"{motion['mean_effect_rms']:12.6f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
