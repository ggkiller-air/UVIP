"""Task-specific π0.5 training with all-absolute prediction targets."""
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
sys.path[:0] = [str(REPO), str(REPO / 'src')]
import numpy as np
import pyarrow.parquet as pq
from openpi.training import config as config_lib
from openpi.shared import normalize
from openpi.policies.sonic_policy import STATE_GROUP_ORDER

TASKS = {
    'hug': ('hug_human', 'Walk up to the person, gently hug them, hold briefly, and release.'),
    'sweep': ('desk_sweep', 'Use your forearm to sweep all objects across the blue divider from one side of the table to the other.'),
    'basket_loading': ('dynamic_load_merged_clean_v2', 'Hold the basket steady while the person loads objects into it.'),
    'composed': ('composed_prompt_corrected_v2', 'Sweep the garbage from the high table into the storage box on the adjacent lower table using your forearm. Then pick up the box by hugging it with both arms, carry it to the black trash bin, and throw the entire box into the bin.'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def snapshot(dataset):
    return {str(p.relative_to(dataset)): digest(p) for p in sorted(dataset.rglob('*'))
            if p.is_file() and p.suffix in ('.parquet', '.mp4', '.json', '.jsonl')}


def code_snapshot():
    paths = [*sorted((REPO / 'src/openpi').rglob('*.py')), REPO / 'scripts/train.py']
    return {str(p.relative_to(REPO)): digest(p) for p in paths}


def prepare(cfg, assets, dataset):
    import av
    info = json.loads((dataset / 'meta/info.json').read_text())
    modality = json.loads((dataset / 'meta/modality.json').read_text())
    files = sorted(dataset.glob('data/**/*.parquet'))
    assert len(files) == info['total_episodes']
    episode_ids = np.arange(len(files))
    np.random.default_rng(cfg.seed).shuffle(episode_ids)
    nval = min(len(files) - 1, max(1, round(len(files) * cfg.val_ratio)))
    val_ids = set(episode_ids[:nval].tolist())
    states, actions, audit = [], [], []
    video_keys = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    assert len(video_keys) == 2
    for expected_id, file in enumerate(files):
        table = pq.read_table(file)
        def array(key):
            x = np.asarray(table[key].to_pylist(), dtype=np.float64)
            assert np.isfinite(x).all(), (file, key, 'nonfinite')
            return x
        eid = int(array('episode_index')[0])
        assert eid == expected_id and np.all(array('episode_index') == eid)
        assert np.all(array('task_index') == 0)
        timestamp = array('timestamp')
        assert np.all(np.diff(timestamp) > 0), (file, 'nonmonotonic timestamps')
        parts = []
        for group in (*STATE_GROUP_ORDER, 'projected_gravity'):
            spec = modality['state'][group]
            parts.append(array(spec.get('original_key', 'observation.state'))[:, spec['start']:spec['end']])
        state = np.concatenate(parts, axis=-1)
        action = np.concatenate([array(k) for k in ('action.motion_token', 'teleop.left_hand_joints', 'teleop.right_hand_joints')], axis=-1)
        assert state.shape == (len(table), 46) and action.shape == (len(table), 78)
        assert len(table) > 43, (file, 'no complete causal/future windows')
        if eid not in val_ids:
            states.append(state)
            actions.append(action)
        tactile = {k: array('observation.tactile_' + k) for k in ('vest', 'left_arm', 'right_arm')}
        assert all(v.shape == (len(table), 256) for v in tactile.values())
        assert all(np.all((v >= 0) & (v <= 255) & (v == np.round(v))) for v in tactile.values())
        assert any(np.any(v) for v in tactile.values()), (file, 'all tactile streams zero')
        for key in video_keys:
            video = dataset / info['video_path'].format(episode_chunk=eid // info['chunks_size'], episode_index=eid, video_key=key)
            with av.open(str(video)) as container:
                frame = next(container.decode(video=0))
                assert frame.width > 0 and frame.height > 0
        audit.append({'episode': eid, 'frames': len(table), 'split': 'val' if eid in val_ids else 'train',
                      'max_timestamp_gap': float(np.diff(timestamp).max()),
                      'tactile': {k: {'max': float(v.max()), 'nonzero_fraction': float(np.mean(v != 0)),
                                       'all_zero': not bool(np.any(v))} for k, v in tactile.items()}})
    assert sum(e['frames'] for e in audit) == info['total_frames']
    stats = {}
    for key, chunks in [('state', states), ('actions', actions)]:
        values = np.concatenate(chunks)
        stats[key] = normalize.NormStats(mean=values.mean(0), std=values.std(0), q01=np.quantile(values, .01, axis=0), q99=np.quantile(values, .99, axis=0))
    normalize.save(assets / cfg.data.repo_id, stats)
    result = {'normalization': 'train episodes only; exact SONIC ordered state/action statistics; no action delta conversion',
              'train_episode_ids': sorted(set(range(len(files))) - val_ids), 'val_episode_ids': sorted(val_ids),
              'episodes': audit, 'manifest': snapshot(dataset)}
    (assets / 'dataset_audit.json').write_text(json.dumps(result, indent=2))
    print('[DATA_AUDIT_PASS]', cfg.data.repo_id, len(files), info['total_frames'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    repo_id, prompt = TASKS[args.task]
    dataset = ROOT / 'data' / repo_id
    assets = ROOT / 'runtime/pi05_tasks_absolute_30k' / args.run
    assets.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(line) for line in (dataset / 'meta/tasks.jsonl').read_text().splitlines() if line.strip()]
    assert tasks == [{'task_index': 0, 'task': prompt}], (repo_id, 'wrong prompt', tasks)
    base = config_lib.get_config('pi05_sonic_jepa')
    cfg = dataclasses.replace(base, exp_name=args.run, project_name='univlat',
        model=dataclasses.replace(base.model, use_delta_targets=False),
        data=dataclasses.replace(base.data, repo_id=repo_id, assets=config_lib.AssetsConfig(assets_dir=str(assets), asset_id=repo_id)),
        weight_loader=dataclasses.replace(base.weight_loader, params_path=str(ROOT / 'models/openpi/openpi-assets/checkpoints/pi05_base/params')),
        checkpoint_base_dir=str(ROOT / 'outputs' / args.task / 'openpi'),
        batch_size=64, fsdp_devices=8, num_workers=4, num_train_steps=30000,
        save_interval=5000, keep_period=5000, eval_interval=1000, val_batches=8,
        log_interval=10, lambda_tactile=.05, lambda_state=.005, lambda_vision=.005, resume=True)
    assert cfg.model.pi05 and cfg.model.use_delta_targets is False
    assert cfg.model.use_tactile and cfg.model.use_tactile_dream and cfg.model.dream_state and cfg.model.dream_vision
    assert cfg.model.use_tactile_temporal and cfg.model.tactile_history_length == 4
    assert (cfg.lambda_tactile, cfg.lambda_state, cfg.lambda_vision) == (.05, .005, .005)
    assert (cfg.num_train_steps, cfg.batch_size, cfg.fsdp_devices) == (30000, 64, 8)
    assert (Path(cfg.weight_loader.params_path) / '_METADATA').is_file()
    if args.prepare_only:
        prepare(cfg, assets, dataset)
    assert (assets / repo_id / 'norm_stats.json').is_file()
    audit = json.loads((assets / 'dataset_audit.json').read_text())
    assert audit['manifest'] == snapshot(dataset), 'Dataset changed after audit'
    effective = dataclasses.asdict(cfg)
    effective.update(verified_prediction_targets=dict(tactile='absolute', state='absolute', vision='absolute'),
                     source_sha256=code_snapshot(), launcher_sha256=digest(Path(__file__)),
                     dataset_tasks=tasks, norm_stats_sha256=digest(assets / repo_id / 'norm_stats.json'),
                     checkpoint_dir=str(cfg.checkpoint_dir))
    contract = assets / 'effective_config.json'
    serialized = json.dumps(effective, default=str, indent=2)
    if args.prepare_only:
        contract.write_text(serialized)
        # Exercise real image decoding, task prompt, all temporal windows and model transforms on CPU.
        from openpi.training import data_loader
        check_cfg = dataclasses.replace(cfg, batch_size=2, num_workers=0)
        for split in ('train', 'val'):
            loader = data_loader.create_data_loader(check_cfg, framework='pytorch', shuffle=False, num_batches=1, split=split)
            obs, action = next(iter(loader))
            assert tuple(action.shape) == (2, 40, 78)
            assert obs.tactile is not None
            print('[BATCH_PASS]', args.task, split, action.shape, flush=True)
        (assets / 'READY').write_text(digest(contract))
        print('[PREPARE_PASS]', args.task, flush=True)
        return
    assert (assets / 'READY').read_text() == digest(contract), 'Unprepared or changed contract'
    assert json.loads(contract.read_text()) == json.loads(serialized), 'Effective config or code drift'
    print('[CONTRACT]', serialized, flush=True)
    import jax
    assert jax.process_count() == 1 and jax.device_count() == 8
    print('[DEVICES]', jax.devices(), flush=True)
    from scripts import train
    train.main(cfg)
    final = Path(cfg.checkpoint_dir) / '29999'
    assert (final / '_CHECKPOINT_METADATA').is_file() and (final / 'params/_METADATA').is_file()
    (assets / 'DONE').write_text(str(final))
    print('[TRAIN_COMPLETED]', args.task, '30000 updates', final, flush=True)


if __name__ == '__main__':
    main()
