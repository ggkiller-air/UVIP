"""Archived Teachers must retain their own input contract and training budget."""
import copy
import hashlib
import json

import pytest
import yaml

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.utils import to_json_serializable
from gr00t.uvip.pretrained import pretrained_config, teacher_path


@pytest.fixture
def archived(tmp_path):
    teacher = tmp_path / 'teacher'
    (teacher / 'experiment_cfg').mkdir(parents=True)
    data = tmp_path / 'data/sweep'
    for name in ('meta', 'data', 'videos'):
        (data / name).mkdir(parents=True)
    (data / 'meta/stats.json').write_text('{"original":true}')
    historical = {'model': {'select_layer': 12}, 'training': {'global_batch_size': 64,
        'max_steps': 50000, 'learning_rate': 1e-4, 'save_steps': 10000, 'save_total_limit': 2,
        'num_gpus': 4, 'eval_strategy': 'no', 'optim': 'adamw_torch'},
        'data': {'datasets': [{'dataset_paths': ['/old/machine/data'],
                              'embodiment_tag': 'unitree_g1_sonic'}]}}
    (teacher / 'experiment_cfg/conf.yaml').write_text(yaml.safe_dump(historical))
    (teacher / 'config.json').write_text(json.dumps({'model_type': 'Gr00tN1d7',
        'use_tactile': True, 'select_layer': 16, 'state_dropout_prob': .2,
        'tactile_representation': 'vest_right_axial_profile'}))
    (teacher / 'trainer_state.json').write_text('{"global_step":50000}')
    (teacher / 'processor_config.json').write_text(json.dumps({'processor_kwargs': {
        'modality_configs': to_json_serializable({'unitree_g1_sonic': MODALITY_CONFIGS['unitree_g1_sonic']})}}))
    recipe = {'task': 'sweep', 'route': 'univlat_ours', 'name': 'sweep_external',
              'teacher_checkpoint': str(teacher), 'teacher_step': 50000,
              'teacher_config_sha256': hashlib.sha256((teacher / 'config.json').read_bytes()).hexdigest(),
              'training': {'save_total_limit': 1000000}}
    return recipe, tmp_path


def test_archived_config_uses_saved_architecture_and_preserves_data(archived):
    recipe, root = archived
    cfg = pretrained_config(recipe, root / 'run', root / 'data', root / 'backbone')
    assert cfg.model.select_layer == 16 and cfg.model.state_dropout_prob == .2
    assert cfg.model.tactile_representation == 'vest_right_axial_profile'
    assert not cfg.data.override_pretraining_statistics
    assert cfg.training.max_steps == 50000 and cfg.training.global_batch_size == 64
    assert cfg.training.optim == 'adamw_torch' and cfg.training.eval_strategy == 'no'
    assert cfg.training.use_ddp and cfg.training.save_total_limit == 1000000
    assert (root / 'data/sweep/meta/stats.json').read_text() == '{"original":true}'
    assert (root / 'run/data/sweep/data').resolve() == root / 'data/sweep/data'


@pytest.mark.parametrize('field,value', [('teacher_step', 10000), ('teacher_config_sha256', 'changed'),
                                        ('route', 'gr00t_native')])
def test_archived_teacher_rejects_wrong_step_config_or_route(archived, field, value):
    recipe, _ = archived
    recipe = copy.deepcopy(recipe)
    recipe[field] = value
    with pytest.raises(ValueError):
        teacher_path(recipe)


@pytest.mark.parametrize('step,target,smoke,expected', [(2,2,True,True),(2,3,True,False),
                                                      (3,2,True,True),(50000,50000,False,True)])
def test_finished_or_resumed_stage_never_takes_an_extra_update(tmp_path,step,target,smoke,expected):
    from types import SimpleNamespace
    from gr00t.uvip.launch import training_already_complete
    folder=tmp_path/f'checkpoint-{step}'
    folder.mkdir()
    (folder/'trainer_state.json').write_text(json.dumps({'global_step':step}))
    config=SimpleNamespace(training=SimpleNamespace(output_dir=str(tmp_path),max_steps=target))
    assert training_already_complete(config,smoke=smoke) is expected
