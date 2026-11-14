"""Reuse an archived task Teacher, including its processor and normalizers."""
from __future__ import annotations

import copy
import json
from dataclasses import fields
from pathlib import Path

import yaml

from gr00t.configs.base_config import Config
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.configs.training.training_config import TrainingConfig
from gr00t.data.dataset.factory import DatasetFactory
from gr00t.data.utils import parse_modality_configs, to_json_serializable
from gr00t.experiment.dist_utils import get_rank
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from .config import atomic_json, digest, prepare_view, runtime_fingerprint


def teacher_path(recipe):
    path = Path(recipe['teacher_checkpoint']).resolve()
    state = json.loads((path / 'trainer_state.json').read_text())
    if state['global_step'] != recipe['teacher_step']:
        raise ValueError('Archived Teacher step does not match recipe')
    if digest(path / 'config.json') != recipe['teacher_config_sha256']:
        raise ValueError('Archived Teacher configuration changed')
    cfg = json.loads((path / 'config.json').read_text())
    if cfg.get('uvip_enabled', False) or bool(cfg['use_tactile']) != (recipe['route'] == 'univlat_ours'):
        raise ValueError('Archived Teacher route does not match recipe')
    return path


def pretrained_config(recipe, root, dataset_root, backbone, *, smoke=False):
    path = teacher_path(recipe)
    # conf.yaml is plain YAML. Never deserialize archived Python YAML/pickle.
    historical = yaml.safe_load((path / 'experiment_cfg/conf.yaml').read_text())
    known = {field.name for field in fields(TrainingConfig)}
    config = Config().load_dict({
        'data': copy.deepcopy(historical['data']),
        'training': {k: v for k, v in historical['training'].items() if k in known},
    })
    config.model = Gr00tN1d7Config.from_pretrained(path, local_files_only=True)
    config.model.model_name = str(Path(backbone).resolve())
    config.uvip_external_teacher = str(path)
    dataset = prepare_view(Path(dataset_root) / recipe['task'], Path(root) / 'data' / recipe['task'])
    if len(config.data.datasets) != 1:
        raise ValueError('Expected a single-task archived Teacher')
    config.data.datasets[0].dataset_paths = [str(dataset)]
    config.data.datasets[0].val_dataset_path = None
    tag = config.data.datasets[0].embodiment_tag
    processor = json.loads((path / 'processor_config.json').read_text())['processor_kwargs']
    config.data.modality_configs = parse_modality_configs({tag: processor['modality_configs'][tag]})
    config.data.override_pretraining_statistics = False
    for key, value in recipe['training'].items():
        if key not in known:
            raise ValueError('Unsupported archived-Teacher training setting: ' + key)
        setattr(config.training, key, value)
    config.training.start_from_checkpoint = str(path)
    config.training.output_dir = str(Path(root) / 'student')
    config.training.experiment_name = recipe['name']
    config.training.save_only_model = False
    config.training.use_ddp = True
    config.training.use_wandb = False
    config.training.upload_checkpoints = False
    config.training.transformers_local_files_only = True
    config.training.transformers_access_token = None
    if smoke:
        config.training.max_steps = 2
        config.training.save_steps = 1
        config.training.logging_steps = 1
        config.training.dataloader_num_workers = 0
        config.data.shard_size = 8
    config.validate()
    return config


def pretrained_dataset(pipeline, save_cfg_dir):
    path = Path(pipeline.config.uvip_external_teacher)
    processor = Gr00tN1d7Processor.from_pretrained(
        path, model_name=pipeline.config.model.model_name,
        transformers_loading_kwargs=pipeline.transformers_loading_kwargs,
        local_files_only=True,
    )
    before = to_json_serializable(processor.state_action_processor.statistics)
    original = json.loads((path / 'statistics.json').read_text())
    if before != original:
        raise ValueError('Archived normalization was not restored exactly')
    processor.statistics = copy.deepcopy(before)
    processor.eval()
    pipeline.processor = processor
    train, validation = DatasetFactory(pipeline.config).build(processor)
    after = to_json_serializable(processor.state_action_processor.statistics)
    if after != before:
        raise ValueError('Dataset factory changed archived Teacher normalization')
    processor.eval()
    if get_rank() == 0:
        atomic_json(Path(save_cfg_dir) / 'dataset_statistics.json', after)
        atomic_json(Path(save_cfg_dir) / 'archived_processor.json', {
            'checkpoint': str(path), 'statistics_sha256': digest(path / 'statistics.json'),
            'processor_sha256': digest(path / 'processor_config.json'),
            'mode': 'eval', 'normalization_preserved': True,
        })
    return train, validation


def require_pretrained_gate(root, recipe):
    report = json.loads((Path(root) / recipe['name'] / 'smoke/SMOKE_PASS.json').read_text())
    if (not report.get('complete') or report.get('world_size') != recipe['training']['num_gpus']
            or report.get('source_fingerprint') != runtime_fingerprint()
            or report.get('recipe') != recipe
            or report.get('teacher_checkpoint') != str(teacher_path(recipe))):
        raise ValueError('Archived Teacher requires a matching GPU label/train/resume smoke')
