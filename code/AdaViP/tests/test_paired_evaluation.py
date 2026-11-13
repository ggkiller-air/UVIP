"""Regression checks for paired evidence and independent success metrics."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adavip.manifeel.paired_evaluation import PairedRolloutRecorder, verify_initial_pair


class DummyEnvironment:
    """Expose aliased per-step arrays and a minimal physical simulator state."""

    def __init__(self) -> None:
        self.num_envs = 2
        self.envs = SimpleNamespace(
            root_state=np.zeros((2, 1, 13)), dof_state=np.zeros((2, 2, 2)),
        )
        self.success = np.zeros(2)
        self.reward = np.zeros(2)

    def reset(self) -> dict:
        """Return minimal unbatched history observations."""
        return {'state': np.zeros((2, 7)), 'front': np.zeros((2, 3, 4, 4))}

    def step(self, action: np.ndarray) -> tuple:
        """Return the same buffers to exercise immediate recording copies."""
        return self.reset(), self.reward, np.zeros(2), {'success': self.success}


def test_records_ever_success_separately_from_official_reward(tmp_path: Path) -> None:
    env = DummyEnvironment()
    recorder = PairedRolloutRecorder(env, tmp_path)
    recorder.reset()
    env.success[:] = [1, 0]
    env.reward[:] = [0, 1]
    recorder.step(np.zeros((2, 6)))
    env.success[:] = 0
    env.reward[:] = 0
    recorder.step(np.zeros((2, 6)))
    report = recorder.save({'test/mean_score': 0.5, 'test/sim_max_reward_0': 0,
                            'test/sim_max_reward_1': 1})
    assert report['success_rate'] == 0.5 and report['official_mean_score'] == 0.5
    assert report['per_environment_success'] == [True, False]
    assert report['per_environment_maximum_reward'] == [0, 1]
    assert report['first_success_step'] == [1, -1]
    assert report['metric_disagreements'] == 2
    assert report['executed_steps'] == 2


def test_initial_snapshot_is_copied_and_cleanup_reset_does_not_replace_it(tmp_path: Path) -> None:
    env = DummyEnvironment()
    recorder = PairedRolloutRecorder(env, tmp_path)
    recorder.reset()
    env.envs.root_state[:] = 1
    recorder.reset()
    assert not recorder.initial['root_state'].any()
    with np.load(tmp_path / 'initial_state.npz') as initial:
        assert not initial['root_state'].any()


def test_recorder_rejects_official_reward_mismatch(tmp_path: Path) -> None:
    recorder = PairedRolloutRecorder(DummyEnvironment(), tmp_path)
    recorder.reset()
    recorder.step(np.zeros((2, 6)))
    with pytest.raises(ValueError, match='disagree'):
        recorder.save({'test/mean_score': 1.0})


def test_recorder_rejects_nonfinite_success(tmp_path: Path) -> None:
    env = DummyEnvironment()
    recorder = PairedRolloutRecorder(env, tmp_path)
    env.success[:] = np.nan
    with pytest.raises(ValueError, match='finite and binary'):
        recorder.step(np.zeros((2, 6)))


def test_initial_pair_is_checked_before_actions(tmp_path: Path) -> None:
    reference_dir = tmp_path / 'reference'
    reference_dir.mkdir()
    candidate_dir = tmp_path / 'candidate'
    candidate_dir.mkdir()
    reference = PairedRolloutRecorder(DummyEnvironment(), reference_dir)
    reference.reset()
    candidate = PairedRolloutRecorder(DummyEnvironment(), candidate_dir, reference_dir)
    candidate.reset()
    assert verify_initial_pair(reference_dir, candidate_dir)['n_envs'] == 2
    changed_dir = tmp_path / 'changed'
    changed_dir.mkdir()
    changed_env = DummyEnvironment()
    changed_env.envs.dof_state[0] = 0.000001
    changed = PairedRolloutRecorder(changed_env, changed_dir, reference_dir)
    with pytest.raises(ValueError, match='dof_state'):
        changed.reset()
    assert not changed.actions
