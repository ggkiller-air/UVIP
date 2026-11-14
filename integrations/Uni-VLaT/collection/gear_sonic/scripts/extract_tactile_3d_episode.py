#!/usr/bin/env python3
"""Convert one LeRobot episode parquet to the Isaac replay NPZ bridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TACTILE_COLUMNS = {
    "vest": "observation.tactile_vest",
    "left_arm": "observation.tactile_left_arm",
    "right_arm": "observation.tactile_right_arm",
}


def find_info(parquet: Path) -> Path:
    for parent in (parquet.parent, *parquet.parents):
        candidate = parent / "meta" / "info.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"could not find meta/info.json above {parquet}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info_path = find_info(args.parquet)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    joint_names = info["features"]["observation.state"]["names"]
    frame = pd.read_parquet(args.parquet)
    state = np.stack(frame["observation.state"].to_numpy()).astype(np.float32)
    payload: dict[str, object] = {
        "state": state,
        "root_orientation": (
            np.stack(frame["observation.root_orientation"].to_numpy()).astype(np.float32)
            if "observation.root_orientation" in frame
            else np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(frame), 1))
        ),
        "init_base_quat": (
            np.asarray(frame["observation.init_base_quat"].iloc[0], dtype=np.float32)
            if "observation.init_base_quat" in frame
            else np.asarray(frame["observation.root_orientation"].iloc[0], dtype=np.float32)
            if "observation.root_orientation" in frame
            else np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ),
        "joint_names": np.asarray(joint_names, dtype=np.str_),
        "fps": np.asarray([float(info.get("fps", 50.0))], dtype=np.float32),
        "timestamps": np.asarray(frame.get("timestamp", np.arange(len(frame)) / float(info.get("fps", 50.0))), dtype=np.float64),
    }
    for short, column in TACTILE_COLUMNS.items():
        payload[short] = (
            np.stack(frame[column].to_numpy()).astype(np.uint8)
            if column in frame
            else np.zeros((len(frame), 256), dtype=np.uint8)
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(f"[tactile-3d] wrote {args.out} ({len(frame)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
