import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policy.ACT.deploy_policy import Policy


def main():
    parser = argparse.ArgumentParser(description="Check ACT weights with synthetic observations, not benchmark scoring.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--task", default="lift_can")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output", default=".runtime/logs/checkpoint-smoke.json")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    if args.run_dir is None and args.task != "lift_can":
        parser.error("--run-dir is required for tasks other than the official lift_can release")
    deploy_config = "deploy.yml" if args.run_dir else "deploy_release_lift_can.yml"
    with open(Path("policy/ACT") / deploy_config) as handle:
        config = yaml.safe_load(handle)
    if args.run_dir:
        config["ckpt_dir"] = str(args.run_dir)
    config.update(task_name=args.task, task_config="demo", device=args.device)
    policy = Policy(config)
    observation = {
        "observation": {
            "head": {"rgb": torch.zeros((270, 480, 3), dtype=torch.uint8)},
            "wrist": {"rgb": torch.zeros((270, 480, 3), dtype=torch.uint8)},
        },
        "tactile": {
            "left_tactile": {"rgb_marker": torch.zeros((240, 320, 3), dtype=torch.uint8)},
            "right_tactile": {"rgb_marker": torch.zeros((240, 320, 3), dtype=torch.uint8)},
        },
        "embodiment": {"joint": torch.from_numpy(np.append(policy.model.stats["qpos_mean"], 0)).float()},
    }
    start = time.perf_counter()
    for step_index in range(args.steps):
        action = policy.model.get_action(policy.encode_obs(observation)).reshape(-1)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise RuntimeError(f"Invalid action at step {step_index}: {action}")
    policy.reset()
    if policy.model.t != 0:
        raise RuntimeError("Policy reset did not clear its timestep")
    if args.device == 'cpu' and torch.cuda.is_initialized():
        raise RuntimeError("CPU smoke test unexpectedly initialized CUDA")
    result = {
        "test": "synthetic_observation_inference_only",
        "benchmark_success_rate": None,
        "device": args.device,
        "task": args.task,
        "torch": torch.__version__,
        "steps": args.steps,
        "elapsed_seconds": time.perf_counter() - start,
        "action_shape": list(action.shape),
        "action_finite": bool(np.isfinite(action).all()),
        "last_action": action.tolist(),
        "checkpoint": config["ckpt_dir"],
        "train_config": "resolved_config.yml" if args.run_dir else config["train_config_name"],
        "hypernet_enabled": policy.model.policy.model.perception_adapter is not None,
        "reset_ok": True,
        "model_device": str(next(policy.model.policy.parameters()).device),
        "cuda_initialized": torch.cuda.is_initialized(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
