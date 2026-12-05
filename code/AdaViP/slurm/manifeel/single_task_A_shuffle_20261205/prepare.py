"""Prepare label-only permutations and bind the exact historical A configuration."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + '\n')


root = Path(__file__).resolve().parent
catalog = Path('/data/wangzihao/outputs/manifeel/single_task_utility_20261123/teacher_student_A_E200_sources.json')
tasks = set(sys.argv[1:])
for item in json.loads(catalog.read_text()):
    task = item['task']
    if task not in tasks:
        continue
    directory = root / task
    directory.mkdir()
    output = directory / 'train'
    output.mkdir()
    (directory / 'preflight').mkdir()
    labels = directory / 'labels'
    labels.mkdir()
    baseline = Path(item['run'])
    cfg = yaml.safe_load((baseline / 'config.yaml').read_text())
    original = Path(cfg['task']['dataset']['labels'])
    source = json.loads((original / 'COMPLETE.json').read_text())
    assert source['contract'] == cfg['uvip']['label_contract'] == item['contract']
    assert Path(cfg['uvip']['teacher']['checkpoint']).stat().st_size == cfg['uvip']['teacher']['bytes']
    assert cfg['uvip']['variant'] == cfg['policy']['obs_encoder']['variant'] == 'A'
    assert all((baseline / 'checkpoints' / f'epoch{e}.ckpt').is_file() for e in (100, 200))
    for name in ('window_index.npy', 'utility.npy'):
        assert digest(original / name) == source['files'][name]
    index = np.load(original / 'window_index.npy', allow_pickle=False)
    utility = np.load(original / 'utility.npy', allow_pickle=False)
    train = np.flatnonzero(index['split'] == 0)
    heldout = np.flatnonzero(index['split'] == 1)
    assert len(train) + len(heldout) == len(index) and len(heldout) > 0
    assert set(index['episode_index'][train]).isdisjoint(index['episode_index'][heldout])
    rows = np.arange(len(index), dtype=np.int64)
    rows[train] = np.random.default_rng(20261109).permutation(train)
    assert np.array_equal(np.sort(rows[train]), train)
    assert utility.shape == (len(index), 2) and np.isfinite(utility).all()
    shuffled = utility[rows]
    assert np.array_equal(shuffled[heldout], utility[heldout])
    assert np.any(shuffled[train] != utility[train])
    np.save(labels / 'utility_permutation.npy', rows, allow_pickle=False)
    np.save(labels / 'utility.npy', shuffled, allow_pickle=False)
    shutil.copyfile(original / 'window_index.npy', labels / 'window_index.npy')
    mapping = {'seed': 20261109, 'scope': 'whole vision/tactile vectors across training windows of one task',
               'task': task, 'raw_labels': str(original), 'raw_contract': source['contract'],
               'raw_utility_sha256': source['files']['utility.npy'], 'baseline_A': str(baseline),
               'permutation_sha256': digest(labels / 'utility_permutation.npy'),
               'train': len(train), 'heldout': len(heldout), 'fixed_points': int(sum(rows[train] == train))}
    write_json(labels / 'shuffle.json', mapping)
    receipt = {'contract': digest(labels / 'shuffle.json'), 'windows': len(index),
               'files': {n: digest(labels / n) for n in ('window_index.npy', 'utility.npy', 'utility_permutation.npy')}}
    write_json(labels / 'COMPLETE.json', receipt)
    with (baseline / 'metrics.jsonl').open() as stream:
        startup = next(r for r in map(json.loads, stream) if r['event'] == 'startup' and r['global_step'] == 0)
    write_json(directory / 'baseline.json', {k: startup[k] for k in ('initial_state_sha256','epoch_steps','parameter_count','provenance')})
    cfg['name'] += '_shuffle'
    cfg['output_dir'] = str(output)
    cfg['resume'] = None
    cfg['runtime']['stop_after_epochs'] = 200
    cfg['runtime']['archive_dir'] = str(Path('/data/wangzihao/archives/manifeel_drop05') / root.name / task)
    cfg['task']['dataset']['labels'] = str(labels)
    cfg['uvip']['label_contract'] = receipt['contract']
    (directory / 'launch.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(task, len(train), len(heldout), cfg['runtime']['checkpoint_every_epochs'], list(cfg['shape_meta']['obs']),flush=True)
