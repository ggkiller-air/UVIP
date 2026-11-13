"""Strictly load a real Stage 2 EMA snapshot and verify reproducible CPU actions."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy.multitask_dp import Policy
from eval_hypernet_suite import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    checkpoint_progress = {key: payload[key] for key in ('epoch', 'cursor', 'global_step')}
    del payload
    named_progress = re.fullmatch(r'epoch(\d+)(?:_step(\d+))?', args.checkpoint.stem)
    if named_progress:
        if checkpoint_progress['epoch'] != int(named_progress[1]):
            raise ValueError('Checkpoint epoch differs from its filename')
        if named_progress[2] and checkpoint_progress['global_step'] != int(named_progress[2]):
            raise ValueError('Checkpoint global step differs from its filename')
    os.environ['UNIVTAC_DP_CHECKPOINT'] = str(args.checkpoint.resolve())
    os.environ['UNIVTAC_DP_WEIGHTS'] = 'ema'
    os.environ['UNIVTAC_DP_CONDITION'] = 'full'
    policy = Policy(dict(task_name='lift_can', bundle_dir=str(args.bundle.resolve()), device='cpu'))
    assert policy.checkpoint_kind == 'univtac-stage2-transformer-t2-v1'
    state = ((policy.model.normalizer.state_min + policy.model.normalizer.state_max) / 2).cpu().numpy()
    image = np.full((256, 256, 3), 127, dtype=np.uint8)
    observation = dict(observation={key: {'rgb': image} for key in ('head', 'wrist')},
                       tactile={f'{side}_gsmini': {'rgb_marker': image} for side in ('left', 'right')},
                       embodiment={'joint': state})

    class Task:
        device = torch.device('cpu')

        def __init__(self):
            self.actions = []

        def take_action(self, action, action_type):
            assert action_type == 'qpos' and action.shape == (8,) and torch.isfinite(action).all()
            assert not torch.is_inference_mode_enabled()
            self.simulator_state = torch.zeros_like(action)
            self.actions.append(action.clone())

    task = Task()
    policy.set_evaluation_seed(2000000)
    for _ in range(8):
        policy.eval(task, observation)
    assert not policy.actions
    task.simulator_state.add_(1)
    policy.reset()
    assert not policy.history and not policy.actions
    policy.set_evaluation_seed(2000000)
    policy.eval(task, observation)
    torch.testing.assert_close(task.actions[0], task.actions[-1], rtol=0, atol=0)
    report = dict(status='passed', checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_progress=checkpoint_progress,
                  checkpoint_sha256=checksum(args.checkpoint), weights='ema', condition='full',
                  inference_steps=policy.model.config['num_inference_steps'], device='cpu',
                  strict_load=True, finite_actions=len(task.actions), reproducible_sampling=True,
                  mutable_simulator_state=True, elapsed_seconds=time.monotonic() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
