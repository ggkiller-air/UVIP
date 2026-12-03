"""Check native task binding, epoch targets and the label-free stage-two dependency."""
import json

import numpy as np
import pytest
from scripts.manifeel.run_drop05_task import REFERENCE, dp_config, stage2_config


@pytest.mark.parametrize("group,cameras,tactile,mask_count", [
    ("A", ["front"], ["left", "right"], 5),
    ("B", ["front", "wrist"], ["right"], 5),
    ("C", ["front"], ["left"], 3),
    ("D", ["front", "side"], ["right"], 5),
    ("E", ["front", "side", "wrist"], ["left", "right"], 8),
])
def test_ball_inputs(group, cameras, tactile, mask_count, tmp_path):
    from adavip.manifeel.usb_dropout import removal_conditions

    cfg = dp_config(f"inputs_{group}", .05, tmp_path, task_id="ball_sorting",
                    checkpoint_every_epochs=50, stop_after_epochs=600)
    keys = [*cameras, *(f"{side}_tactile_camera_taxim" for side in tactile)]
    for meta in (cfg.shape_meta, cfg.policy.shape_meta, cfg.policy.obs_encoder.shape_meta,
                 cfg.task.dataset.shape_meta, cfg.task.env_runner.shape_meta):
        assert list(meta.obs) == [*keys, "state"] and list(meta.action.shape) == [7]
    _, masks = removal_conditions(keys)
    assert len(masks) == len(masks.unique(dim=0)) == mask_count
    assert masks[0].all() and not masks[1:].all(dim=1).any()
    assert cfg.policy.dropout_probability == .05
    assert (cfg.training.num_epochs, cfg.runtime.stop_after_epochs, cfg.runtime.checkpoint_every_epochs) == (1000, 600, 50)


@pytest.mark.parametrize('task,epoch', REFERENCE.items())
def test_reference_and_label_free_stage2(task, epoch, tmp_path):
    (tmp_path/'contract.json').write_text(json.dumps({'teachers': {'05': {'task': task}}}))
    dp = dp_config('paper', .05, tmp_path, task_id=task, checkpoint_every_epochs=10,
                   stop_after_epochs=2*epoch)
    cfg = stage2_config('B', '05', tmp_path, labels_root=tmp_path, task_id=task,
                        teacher_rates=('05',), require_labels=False, stop_epoch=200, save_every=10)
    camera = 'front' if task in ('ball_sorting', 'peg_reorientation', 'object_search') else 'wrist'
    for run, stop in [(dp, 2*epoch), (cfg, 200)]:
        assert run.task.name == task and run.training.num_epochs == 1000
        assert run.runtime.stop_after_epochs == stop and run.runtime.checkpoint_every_epochs == 10
        assert run.shape_meta == run.policy.obs_encoder.shape_meta == run.task.dataset.shape_meta
        assert list(run.shape_meta.obs) == [camera, 'right_tactile_camera_taxim', 'state']
    assert cfg.task.dataset.labels is None and cfg.policy.full_input_probability == 1


def test_partial_submission_can_resume_without_duplicate_jobs(tmp_path, monkeypatch):
    """An overload quota leaves supervised students pending and allows B/D through."""
    from types import SimpleNamespace
    from scripts.manifeel import submit_drop05_tasks as launcher

    task = 'power_plug_insertion'
    (tmp_path / 'evidence').mkdir()
    (tmp_path / 'evidence/native_inputs.json').write_text(json.dumps({task: {}}))
    monkeypatch.setattr(launcher, 'common_time_limit', lambda: ('2-00:00:00', {}))
    accepted = []
    quota = True

    def submit(command, **kwargs):
        stage = command[-1]
        if stage == 'drop05' and quota:
            return SimpleNamespace(returncode=1, stderr='QOSMaxSubmitJobPerUserLimit')
        assert stage not in accepted
        accepted.append(stage)
        return SimpleNamespace(returncode=0, stdout=str(100 + len(accepted)))

    monkeypatch.setattr(launcher.subprocess, 'run', submit)
    launcher.submit(tmp_path, watch=False)
    assert set(accepted) == {'smoke', 'reference', 'continue', 'B', 'D'}
    (tmp_path / task / 'contract.json').write_text('{}')
    quota = False
    launcher.submit(tmp_path, watch=False)
    launcher.submit(tmp_path, watch=False)
    receipt = json.loads((tmp_path / 'submissions.json').read_text())
    assert len(receipt) == 8
    assert receipt[f'{task}/drop05']['afterok'] is None
    for stage in ('B', 'D'):
        assert receipt[f'{task}/{stage}']['afterok'] == receipt[f'{task}/reference']['id']
    for stage in ('A', 'C'):
        assert receipt[f'{task}/{stage}']['afterok'] == receipt[f'{task}/drop05']['id']


@pytest.mark.parametrize('variant', ['A', 'C'])
def test_constant_zero_training_utility(variant, tmp_path):
    label_dir = tmp_path / 'drop05'
    label_dir.mkdir()
    (label_dir / 'COMPLETE.json').write_text('{}')
    (tmp_path / 'contract.json').write_text(json.dumps({'teachers': {'05': {}}}))
    index = np.array([(0,), (0,), (1,)], dtype=[('split', 'i8')])
    np.save(label_dir / 'window_index.npy', index)
    np.save(label_dir / 'utility.npy', [[0., 3.], [0., -3.], [7., 10.]])
    cfg = stage2_config(variant, '05', tmp_path / variant, labels_root=tmp_path,
                        task_id='peg_reorientation', teacher_rates=('05',))
    assert list(cfg.policy.utility_rms) == [1., 3.]


def test_stage2_resumes_at_revised_stop(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from scripts.manifeel import run_drop05_task

    task = 'gear_assembly'
    run = tmp_path / 'B'
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'checkpoints/latest.ckpt').touch()
    (tmp_path / 'contract.json').write_text(json.dumps({'teachers': {'05': {'task': task}}}))
    previous = stage2_config('B', '05', run, labels_root=tmp_path, teacher_rates=('05',),
                             task_id=task, require_labels=False, stop_epoch=300, save_every=10)
    OmegaConf.save(previous, run / 'config.yaml')
    monkeypatch.setattr(run_drop05_task.hydra.utils, 'instantiate', lambda config: None)

    class ConfigChecked(Exception):
        pass

    def check_workspace(cfg):
        assert cfg.name == previous.name
        assert cfg.runtime.stop_after_epochs == 200
        assert cfg.training.num_epochs == 1000
        assert cfg.resume == str(run / 'checkpoints/latest.ckpt')
        raise ConfigChecked

    monkeypatch.setattr(run_drop05_task.hydra.utils, 'get_class', lambda target: check_workspace)
    with pytest.raises(ConfigChecked):
        run_drop05_task.train(tmp_path, task, 'B', tmp_path / 'archive')
