"""Six paired experiment recipes, resolved through the native finetune CLI."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[4]
TASKS = ("sweep", "basket_loading", "composed")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def runtime_fingerprint():
    roots=[REPO/'training/gr00t/gr00t',REPO/'training/gr00t/examples/uvip']
    files={str(path.relative_to(REPO)):digest(path) for root in roots for path in sorted(root.rglob('*'))
           if path.is_file() and path.suffix in ('.py','.json','.sh','.sbatch')}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def require_gpu_gate(root,routes=('gr00t_native','univlat_ours')):
    fingerprint=runtime_fingerprint()
    for route in routes:
        file=Path(root)/f'sweep_{route}_uvip/smoke/SMOKE_PASS.json'
        report=json.loads(file.read_text())
        if not report.get('complete') or report.get('world_size')!=4 or report.get('source_fingerprint')!=fingerprint:
            raise ValueError('Formal training requires a passing four-GPU smoke from the same source')


def require_cpu_baseline_gate(root,recipe):
    """Native Teacher training does not depend on untrained UVIP adapters."""
    report=json.loads((Path(root)/'cpu_validation.json').read_text())
    if (not report.get('complete') or report.get('source_fingerprint')!=runtime_fingerprint()
            or report.get('recipes',{}).get(recipe['name'])!=recipe):
        raise ValueError('Native/taconly Teacher requires matching real-data CPU validation')


def read_recipe(path):
    recipe = json.loads(Path(path).read_text())
    if recipe['task'] not in TASKS or recipe['route'] not in ('gr00t_native', 'univlat_ours', 'gr00t_taconly'):
        raise ValueError('Unknown task/route')
    if recipe['route']=='gr00t_taconly' and recipe['tactile_mode']!='taconly':
        raise ValueError('The taconly route must not enable dreaming/temporal objectives')
    if recipe['training']['save_total_limit'] < 1000000:
        raise ValueError('All periodic checkpoints must be retained')
    if recipe['training'].get('gradient_accumulation_steps', 1) != 1:
        raise ValueError('Native ours EMA updates per forward; use accumulation=1')
    return recipe


def prepare_view(source, destination):
    """Keep native statistics generation away from the immutable data release."""
    source, destination = Path(source).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if not (destination/'meta').exists():
        shutil.copytree(source/'meta', destination/'meta')
    for name in ('data', 'videos'):
        target = destination/name
        if target.is_symlink():
            if target.resolve() != source/name:
                raise ValueError('Dataset view points to a different release')
        elif target.exists():
            raise ValueError('Dataset view must use immutable data/video symlinks')
        else:
            target.symlink_to(source/name, target_is_directory=True)
    return destination


def prepare_tactile(recipe, root):
    from gr00t.data.tactile_layout import get_region_keys, get_region_sizes, get_valid_idx

    contract = REPO / recipe['tactile_contract']
    values = json.loads(contract.read_text())['tactile_preprocessing']
    # Fail rather than silently transplant a different sensor channel ordering.
    if values['tactile_valid_idx'] != list(get_valid_idx()) or values['tactile_region_sizes'] != list(get_region_sizes()):
        raise ValueError('Task preprocessing differs from native G1 channel layout')
    converted = {'region_keys': get_region_keys(), 'source_sha256': digest(contract)}
    for key in ('region_scales','region_mask','deadband','representation','circular_axis',
                'left_circular_axis','right_circular_axis','axial_top_k','axial_shift_max',
                'device_dropout_prob','axial_encoder_type','axial_cnn_channels','axial_cnn_bins'):
        if 'tactile_'+key in values:
            converted[key] = values['tactile_'+key]
    path = Path(root)/'tactile_preprocessing.json'
    atomic_json(path, converted)
    return path


def fit_training_statistics(dataset, config):
    """Precompute native statistics using exactly the factory's training split.

    Only private experiment metadata is written. Both paired routes consume
    these same fitted values; held-out episodes never enter fitting.
    """
    import numpy as np
    from gr00t.data.stats import calculate_dataset_statistics

    metadata=dataset/'meta'
    episodes=[json.loads(line) for line in (metadata/'episodes.jsonl').read_text().splitlines() if line.strip()]
    ids=[row['episode_index'] for row in episodes]
    if ids!=list(range(len(ids))):
        raise ValueError('The native split assumes contiguous episode IDs')
    val_count=min(len(ids)-1,max(1,round(len(ids)*config.training.eval_set_split_ratio)))
    shuffled=np.arange(len(ids));np.random.default_rng(config.data.seed).shuffle(shuffled)
    validation=sorted(shuffled[:val_count].tolist()) if config.training.eval_strategy!='no' else []
    training=sorted(set(ids)-set(validation))
    info=json.loads((metadata/'info.json').read_text())
    paths=[dataset/info['data_path'].format(episode_chunk=eid//info.get('chunks_size',1000),episode_index=eid)
           for eid in training]
    receipt={'train_episode_ids':training,'validation_episode_ids':validation,
             'parquet_sha256':{str(p.relative_to(dataset)):digest(p) for p in paths}}
    path=metadata/'uvip_train_only_statistics.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if previous['source']!=receipt or previous['statistics_sha256']!=digest(metadata/'stats.json'):
            raise ValueError('Statistics source/split changed; create a new experiment directory')
        return
    features=[key for key,value in info['features'].items() if 'float' in value['dtype']]
    stats=calculate_dataset_statistics(paths,features)
    atomic_json(metadata/'stats.json',stats)
    atomic_json(path,{'source':receipt,'statistics_sha256':digest(metadata/'stats.json')})


def native_config(recipe, root, dataset_root, base_model, *, smoke=False):
    """Use the native CLI as the single source of default/model/data semantics."""
    from gr00t.experiment import experiment

    root = Path(root).resolve()
    dataset = prepare_view(Path(dataset_root)/recipe['task'], root/'data'/recipe['task'])
    training = copy.deepcopy(recipe['training'])
    if smoke:
        training.update(num_gpus=1, global_batch_size=1, max_steps=2, save_steps=1,
                        eval_steps=1, eval_batches=1, eval_batch_size=1,
                        dataloader_num_workers=0, shard_size=8, num_shards_per_epoch=1)
    args = ['uvip-native-config', '--base-model-path', str(base_model), '--dataset-path',str(dataset),
            '--embodiment-tag','unitree_g1_sonic','--output-dir',str(root/'teacher'),
            '--tactile-mode',recipe['tactile_mode'],'--no-use-wandb']
    for name,value in training.items():
        if name == 'gradient_accumulation_steps':
            continue  # native CLI does not expose it; enforce 1 above
        args.extend(['--'+name.replace('_','-'), str(value)])
    if recipe['route']=='univlat_ours':
        args.extend(['--tactile-history-length','4','--predictor-tactile-source','post_dit',
                     '--lambda-tactile','0.05','--lambda-state','0.005','--lambda-vision','0.005',
                     '--tactile-preprocess-config',str(prepare_tactile(recipe,root))])
    elif recipe['route']=='gr00t_taconly':
        args.extend(['--tactile-history-length','1','--lambda-tactile','0',
                     '--lambda-state','0','--lambda-vision','0'])
    result=[]
    previous=sys.argv
    try:
        sys.argv=args
        with patch.object(experiment,'run',lambda config:result.append(config)):
            runpy.run_module('gr00t.experiment.launch_finetune',run_name='__main__')
    finally:
        sys.argv=previous
    if len(result)!=1:
        raise RuntimeError('Native CLI did not produce exactly one config')
    config=result[0]
    config.training.save_only_model=False
    config.training.use_ddp=True
    config.training.gradient_accumulation_steps=1
    config.training.logging_steps=1 if smoke else 10
    config.training.transformers_local_files_only=True
    fit_training_statistics(dataset,config)
    return config
