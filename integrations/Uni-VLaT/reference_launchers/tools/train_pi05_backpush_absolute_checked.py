"""Back-Tap Walking training with absolute prediction targets."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys

from release_paths import workspace_root, openpi_repo

ROOT = workspace_root()
REPO = openpi_repo()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
import pyarrow.parquet as pq
from openpi.training import config as config_lib
from openpi.shared import normalize
from openpi.policies.sonic_policy import STATE_GROUP_ORDER


def prepare(assets):
    dataset = ROOT / 'data/back_push_walk'
    info = json.loads((dataset / 'meta/info.json').read_text())
    modality = json.loads((dataset / 'meta/modality.json').read_text())
    states, actions, audit, manifest = [], [], [], []
    files = sorted(dataset.glob('data/**/*.parquet'))
    for file in files:
        table = pq.read_table(file)
        def array(key):
            x = np.asarray(table[key].to_pylist(), dtype=np.float64)
            assert np.isfinite(x).all(), (file, key, 'nonfinite')
            return x
        parts = []
        for group in (*STATE_GROUP_ORDER, 'projected_gravity'):
            spec = modality['state'][group]
            parts.append(array(spec.get('original_key', 'observation.state'))[:, spec['start']:spec['end']])
        states.append(np.concatenate(parts, axis=-1))
        actions.append(np.concatenate([array(k) for k in ('action.motion_token', 'teleop.left_hand_joints', 'teleop.right_hand_joints')], axis=-1))
        tactile = {k: array('observation.tactile_' + k) for k in ('vest', 'left_arm', 'right_arm')}
        assert np.any(tactile['vest'] != 0), (file, 'entire vest is zero')
        audit.append({'episode': file.stem, 'frames': len(states[-1]), 'tactile': {k: {'max': float(v.max()), 'nonzero_fraction': float(np.mean(v != 0))} for k, v in tactile.items()}})
        manifest.append({'file': str(file.relative_to(dataset)), 'sha256': hashlib.sha256(file.read_bytes()).hexdigest()})
    assert len(files) == info['total_episodes']
    assert sum(len(x) for x in states) == info['total_frames']
    stats = {}
    for key, chunks, dim in [('state', states, 46), ('actions', actions, 78)]:
        values = np.concatenate(chunks)
        assert values.shape == (info['total_frames'], dim)
        stats[key] = normalize.NormStats(mean=values.mean(0), std=values.std(0), q01=np.quantile(values, .01, axis=0), q99=np.quantile(values, .99, axis=0))
    normalize.save(assets / 'back_push_walk', stats)
    (assets / 'dataset_audit.json').write_text(json.dumps({'normalization': 'exact per-frame parquet statistics, SONIC state reordered by modality.json; no action delta conversion', 'episodes': audit, 'manifest': manifest}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    assets = ROOT / 'runtime/pi05_backpush_absolute_30k' / args.run
    assets.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(assets)
    base = config_lib.get_config('pi05_sonic_jepa')
    cfg = dataclasses.replace(base,
        exp_name=args.run, project_name='univlat',
        model=dataclasses.replace(base.model, use_delta_targets=False),
        data=dataclasses.replace(base.data, repo_id='back_push_walk', assets=config_lib.AssetsConfig(assets_dir=str(assets), asset_id='back_push_walk')),
        weight_loader=dataclasses.replace(base.weight_loader, params_path=str(ROOT / 'models/openpi/openpi-assets/checkpoints/pi05_base/params')),
        checkpoint_base_dir=str(ROOT / 'outputs/back_push_walk/openpi'),
        batch_size=64, fsdp_devices=8, num_workers=4, num_train_steps=30000,
        save_interval=5000, keep_period=5000, eval_interval=1000, val_batches=8,
        log_interval=10, lambda_tactile=.05, lambda_state=.005, lambda_vision=.005,
        resume=True,
    )
    assert cfg.model.pi05 and cfg.model.use_delta_targets is False
    assert cfg.model.use_tactile and cfg.model.use_tactile_dream and cfg.model.dream_state and cfg.model.dream_vision
    assert cfg.model.use_tactile_temporal and cfg.model.tactile_history_length == 4
    assert cfg.num_train_steps == 30000 and cfg.fsdp_devices == 8
    assert cfg.data.repo_id == 'back_push_walk'
    assert (assets / 'back_push_walk/norm_stats.json').is_file()
    assert (Path(cfg.weight_loader.params_path) / '_METADATA').is_file()
    effective = dataclasses.asdict(cfg)
    effective['verified_prediction_targets'] = dict(tactile='absolute', state='absolute', vision='absolute')
    effective['source_sha256'] = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [REPO / 'scripts/train.py', REPO / 'src/openpi/models/pi0.py', REPO / 'src/openpi/training/config.py', REPO / 'src/openpi/training/data_loader.py']}
    effective['dataset_tasks'] = (ROOT / 'data/back_push_walk/meta/tasks.jsonl').read_text()
    (assets / 'effective_config.json').write_text(json.dumps(effective, default=str, indent=2))
    print('[CONTRACT]', json.dumps(effective, default=str), flush=True)
    if args.prepare_only:
        print('[PREPARE_PASS]', flush=True)
        return
    import jax
    assert jax.process_count() == 1 and jax.device_count() == 8
    print('[DEVICES]', jax.devices(), flush=True)
    from scripts import train
    train.main(cfg)
    print('[TRAIN_COMPLETED] 30000 updates', flush=True)


if __name__ == '__main__':
    main()
