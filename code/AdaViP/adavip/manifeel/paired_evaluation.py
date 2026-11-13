"""Record paired simulator initial conditions and complete per-step outcomes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def array_copy(value: Any) -> np.ndarray:
    """Copy a tensor or array immediately, avoiding mutable simulator aliases."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def verify_initial_pair(reference_dir: Path, candidate_dir: Path) -> dict:
    """Require bitwise identical physical state and every initial sensor input."""
    with np.load(reference_dir / 'initial_state.npz') as reference, np.load(candidate_dir / 'initial_state.npz') as candidate:
        if set(reference.files) != set(candidate.files):
            raise ValueError('Initial simulator state keys differ')
        for key in reference.files:
            if reference[key].dtype != candidate[key].dtype or not np.array_equal(reference[key], candidate[key]):
                raise ValueError(f'Initial simulator state differs: {key}')
        keys = sorted(reference.files)
    reference_hashes = json.loads((reference_dir / 'initial_observation_hashes.json').read_text())
    candidate_hashes = json.loads((candidate_dir / 'initial_observation_hashes.json').read_text())
    if reference_hashes != candidate_hashes:
        raise ValueError('Initial per-environment sensor observations differ')
    return {'bitwise_equal': True, 'state_keys': keys,
            'observation_keys': sorted(reference_hashes),
            'n_envs': len(reference_hashes['state'])}


class PairedRolloutRecorder:
    """Observe an unmodified per-step simulator and its first reset only."""

    TASK_KEYS = (
        'plug_pos', 'socket_pos', 'plug_quat', 'socket_quat', 'fingertip_midpoint_pos',
        'gear_pos', 'base_pos', 'keypoints_plug', 'keypoints_socket',
        'keypoints_gear', 'keypoints_base', 'progress_buf', 'reset_buf',
    )

    def __init__(self, env: Any, output_dir: Path, reference_dir: Path | None = None) -> None:
        self.env = env
        self.output_dir = output_dir
        self.reference_dir = reference_dir
        self.initial: dict[str, np.ndarray] = {}
        self.observation_hashes: dict[str, list[str]] = {}
        self.success: list[np.ndarray] = []
        self.reward: list[np.ndarray] = []
        self.timeouts: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.task_states: dict[str, list[np.ndarray]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, **kwargs: Any) -> Any:
        """Save physical state and each initial input before the first action."""
        observation = self.env.reset(**kwargs)
        if not self.initial:
            task = self.env.envs
            for key in ('root_state', 'dof_state', 'body_state', *self.TASK_KEYS):
                if hasattr(task, key):
                    self.initial[key] = array_copy(getattr(task, key))
            self.initial['observation_state'] = array_copy(observation['state'])
            for key, value in observation.items():
                values = array_copy(value)
                self.observation_hashes[key] = [
                    hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()
                    for item in values
                ]
            if not all(key in self.initial for key in ('root_state', 'dof_state')):
                raise ValueError('Paired evaluation requires actor roots and DOF state')
            np.savez_compressed(self.output_dir / 'initial_state.npz', **self.initial)
            (self.output_dir / 'initial_observation_hashes.json').write_text(
                json.dumps(self.observation_hashes, indent=2) + '\n')
            if self.reference_dir is not None:
                audit = verify_initial_pair(self.reference_dir, self.output_dir)
                (self.output_dir / 'initial_pair_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        return observation

    def step(self, action: np.ndarray) -> tuple[Any, Any, Any, Any]:
        """Capture task success separately from wrapper reward on every step."""
        observation, reward, done, info = self.env.step(action)
        if 'success' not in info:
            raise ValueError('Missing per-environment _check_success() information')
        success = array_copy(info['success']).reshape(self.num_envs)
        if not np.isfinite(success).all() or not np.isin(success, (0, 1)).all():
            raise ValueError('Task success must be finite and binary per environment')
        self.success.append(success.astype(bool))
        self.reward.append(array_copy(reward).reshape(self.num_envs))
        self.timeouts.append(array_copy(info.get('time_outs', np.zeros(self.num_envs))).reshape(self.num_envs))
        self.actions.append(array_copy(action))
        task = self.env.envs
        for key in self.TASK_KEYS:
            if hasattr(task, key):
                self.task_states.setdefault(key, []).append(array_copy(getattr(task, key)))
        return observation, reward, done, info

    def save(self, runner_results: dict) -> dict:
        """Validate independent metrics and persist all rollout-level evidence."""
        success = np.stack(self.success, axis=1)
        reward = np.stack(self.reward, axis=1)
        timeouts = np.stack(self.timeouts, axis=1)
        ever_success = success.any(axis=1)
        maximum_reward = reward.max(axis=1)
        if not np.isclose(maximum_reward.mean(), runner_results['test/mean_score']):
            raise ValueError('Recorded maximum rewards disagree with official mean_score')
        for index, value in enumerate(maximum_reward):
            if not np.isclose(value, runner_results[f'test/sim_max_reward_{index}']):
                raise ValueError('Recorded reward disagrees with official per-environment reward')
        first_success = np.where(ever_success, success.argmax(axis=1) + 1, -1)
        values = {
            'success': success, 'reward': reward, 'timeouts': timeouts,
            'actions': np.stack(self.actions, axis=1),
            'ever_success': ever_success, 'maximum_reward': maximum_reward,
            'first_success_step': first_success,
        }
        values.update({f'task_{key}': np.stack(items, axis=1)
                       for key, items in self.task_states.items()})
        np.savez_compressed(self.output_dir / 'rollouts.npz', **values)
        summary = {
            'success_rate': float(ever_success.mean()),
            'official_mean_score': float(maximum_reward.mean()),
            'success_definition': 'any per-step simulator _check_success() over the complete rollout',
            'mean_score_definition': 'mean of each environment maximum wrapper reward',
            'n_envs': int(success.shape[0]), 'executed_steps': int(success.shape[1]),
            'successes': int(ever_success.sum()),
            'any_timeout': bool(timeouts.any()),
            'metric_disagreements': int(np.count_nonzero(ever_success != maximum_reward.astype(bool))),
            'per_environment_success': ever_success.tolist(),
            'per_environment_maximum_reward': maximum_reward.tolist(),
            'first_success_step': first_success.tolist(),
        }
        (self.output_dir / 'rollout_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary
