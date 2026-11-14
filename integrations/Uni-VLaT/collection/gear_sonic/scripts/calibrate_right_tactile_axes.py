#!/usr/bin/env python3
"""Determine which right-sleeve grid axis is axial vs circumferential.

This diagnostic only subscribes to tactile ZMQ. It never sends a robot command.
Each prompted pose should be held steady until collection finishes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.utils.inference.tactile_ablation import infer_arm_grid_axes
from gear_sonic.utils.inference.tactile_subscriber import TactileSubscriber


PROMPTS = (
    ("baseline", "Do not touch the right sleeve."),
    ("proximal", "Hold one press near the shoulder on a marked sleeve line."),
    ("distal", "Hold one press near the wrist on that SAME sleeve line."),
    ("side_a", "Hold one press at mid-arm on one side of the sleeve."),
    ("side_b", "Hold one press at the SAME height on the opposite sleeve side."),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.123.164")
    parser.add_argument("--port", type=int, default=5558)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--deadband", type=float, default=2.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/tactile_calibration/right_arm_axes"),
    )
    return parser.parse_args()


def collect(subscriber: TactileSubscriber, seconds: float) -> np.ndarray:
    deadline = time.monotonic() + seconds
    frames: list[np.ndarray] = []
    while time.monotonic() < deadline:
        sample = subscriber.read()
        if sample is not None:
            frames.append(sample["right_arm"].copy())
        time.sleep(0.02)
    if len(frames) < 3:
        raise RuntimeError(
            f"received only {len(frames)} fresh right-arm samples; "
            f"tactile status: {subscriber.status()}"
        )
    return np.stack(frames)


def main() -> int:
    args = parse_args()
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive")
    destination = args.output.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    destination.mkdir(parents=True)

    subscriber = TactileSubscriber(args.host, args.port, max_age_sec=0.1)
    samples: dict[str, np.ndarray] = {}
    try:
        print("READ-ONLY diagnostic: no robot commands will be sent.")
        for name, prompt in PROMPTS:
            input(f"\n{prompt}\nPress Enter, then keep holding for {args.seconds:.1f}s... ")
            samples[name] = collect(subscriber, args.seconds)
            print(f"  captured {len(samples[name])} fresh samples")
    finally:
        subscriber.close()

    medians = {name: np.median(frames, axis=0) for name, frames in samples.items()}
    result = infer_arm_grid_axes(
        medians["baseline"],
        medians["proximal"],
        medians["distal"],
        medians["side_a"],
        medians["side_b"],
        deadband=args.deadband,
    )
    result.update(
        {
            "host": args.host,
            "port": args.port,
            "seconds_per_pose": args.seconds,
            "deadband": args.deadband,
            "warning": "This infers intrinsic grid axes, not absolute taxel registration. Repeat after sensor rewiring/remapping or if the sleeve is flipped end-for-end; ordinary circumferential rotation does not change the result.",
        }
    )
    with (destination / "samples.npz").open("wb") as stream:
        np.savez(stream, **samples)
    (destination / "report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\naxial axis: {result['axial_axis']}")
    print(f"circular axis: {result['circular_axis']}")
    print(f"confidence margin: {result['confidence_margin_cells']:.3f} grid cells")
    print(f"report: {destination / 'report.json'}")
    if result["confidence_margin_cells"] < 1.0:
        print("WARNING: ambiguous result; repeat with firmer, better-separated presses.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
