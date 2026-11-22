"""Verify released quantiles against all local training anchors without changing them."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

TASKS = ("insert_hole", "insert_tube", "lift_bottle", "lift_can", "pull_out_key", "put_bottle_in_shelf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/wangzihao/datasets/univtac/isaac45"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for task in TASKS:
        document = json.loads((args.teachers/task/"global_step_20000/norm_stats.json").read_text())
        states, actions, episodes = [], [], []
        recorded = document["metadata"]["episodes"]
        for index in range(50):
            path = args.data/task/"hdf5"/f"{index}.hdf5"
            with h5py.File(path) as handle:
                state = np.asarray(handle["embodiment/joint"][:, :8], dtype=np.float32)
                for key in ("tactile/left_gsmini/rgb", "tactile/right_gsmini/rgb"):
                    if len(handle[key]) != len(state):
                        raise ValueError(f"Mismatched RGB length in {path}: {key}")
            if recorded[index]["episode"] != index or recorded[index]["frames"] != len(state):
                raise ValueError(f"Different released episode {task}/{index}")
            offsets = np.minimum(np.arange(len(state))[:,None]+np.arange(50), len(state)-1)
            action = state[offsets].copy()
            action[..., :7] -= state[:,None,:7]
            states.append(state)
            actions.append(action.reshape(-1,8))
            episodes.append(dict(episode=index, frames=len(state), joint_sha256=hashlib.sha256(state.tobytes()).hexdigest()))
        errors = {}
        for name, parts in (("state", states), ("actions", actions)):
            values = np.concatenate(parts).astype(np.float64)
            q01,q99 = np.quantile(values,[.01,.99],axis=0)
            actual = dict(mean=values.mean(0), std=values.std(0), q01=q01, q99=q99)
            for key,value in actual.items():
                expected = np.asarray(document["norm_stats"][name][key])
                np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-8,
                                           err_msg=f"{task} {name}.{key} mismatch")
                errors[f"{name}.{key}"] = float(np.max(np.abs(value-expected)))
        frames = sum(x["frames"] for x in episodes)
        report[task] = dict(anchors=frames, warmup_updates=math.ceil(frames/64),
                            maximum_errors=errors, episodes=episodes)
        print(task, frames, "warmup", math.ceil(frames/64), "normalizer verified", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
