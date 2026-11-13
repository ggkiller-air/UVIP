"""Exercise real checkpoint inference and CPU scheduler timesteps without Isaac."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy.multitask_dp import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    policy = Policy(dict(task_name="lift_can", bundle_dir=str(args.bundle),
                         device=args.device, epoch=600, weights="ema", condition="full"))
    sample = torch.randn(1, policy.model.horizon, 8, device=policy.device)
    conditioning = torch.randn(1, policy.model.config["token_dim"], device=policy.device)
    with torch.inference_mode():
        cpu_step = policy.model.model(sample, torch.tensor(99), conditioning)
        device_step = policy.model.model(sample, torch.tensor(99, device=policy.device), conditioning)
        integer_step = policy.model.model(sample, 99, conditioning)
    torch.testing.assert_close(cpu_step, device_step)
    torch.testing.assert_close(cpu_step, integer_step)
    state = ((policy.model.normalizer.state_min + policy.model.normalizer.state_max) / 2).cpu().numpy()
    image = np.full((256, 256, 3), 127, dtype=np.uint8)
    observation = dict(
        observation={key: {"rgb": image} for key in ("head", "wrist")},
        tactile={f"{side}_gsmini": {"rgb_marker": image} for side in ("left", "right")},
        embodiment={"joint": state},
    )

    class Task:
        device = policy.device
        actions = []

        def take_action(self, action, action_type):
            assert action_type == "qpos" and action.shape == (8,)
            assert action.device == policy.device and torch.isfinite(action).all()
            assert not torch.is_inference_mode_enabled()
            self.simulator_state = torch.zeros_like(action)
            self.actions.append(action.cpu().tolist())

    task = Task()
    policy.set_evaluation_seed(3000000)
    for _ in range(9):
        policy.eval(task, observation)
    assert len(task.actions) == 9 and len(policy.actions) == 7
    task.simulator_state.add_(1)
    policy.reset()
    assert not policy.history and not policy.actions
    policy.set_evaluation_seed(3000000)
    policy.eval(task, observation)
    assert np.allclose(task.actions[0], task.actions[-1], rtol=0, atol=0)
    report = dict(status="passed", device=str(policy.device), checkpoint="epoch0600.ckpt",
                  weights="ema", condition="full", ddpm_steps=policy.model.config["num_inference_steps"],
                  cpu_timestep_matches_device_timestep=True, finite_actions=len(task.actions),
                  queue_and_reset_passed=True, mutable_simulator_state=True,
                  episode_sampling_reproducible=True,
                  elapsed_seconds=time.monotonic() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
