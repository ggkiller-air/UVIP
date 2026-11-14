"""Human–Robot Hugging training with robust quantile normalization."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
import train_pi05_task_absolute_checked as base

original_prepare = base.prepare
original_snapshot = base.code_snapshot


def code_snapshot():
    result = original_snapshot()
    result['external_hug_normsafe_launcher_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


def prepare(cfg, assets, dataset):
    assert cfg.data.repo_id == 'hug_human'
    original_prepare(cfg, assets, dataset)
    audit_path = assets / 'dataset_audit.json'
    audit = json.loads(audit_path.read_text())
    train_ids = set(audit['train_episode_ids'])
    modality = json.loads((dataset / 'meta/modality.json').read_text())
    arrays = {'state': [], 'actions': []}
    training = []
    for file in sorted(dataset.glob('data/**/*.parquet')):
        t = pq.read_table(file)
        def array(k):
            return np.asarray(t[k].to_pylist(), dtype=np.float64)
        parts = []
        for group in (*base.STATE_GROUP_ORDER, 'projected_gravity'):
            spec = modality['state'][group]
            parts.append(array(spec.get('original_key', 'observation.state'))[:, spec['start']:spec['end']])
        arrays['state'].append(np.concatenate(parts, axis=-1))
        arrays['actions'].append(np.concatenate([array(k) for k in ('action.motion_token', 'teleop.left_hand_joints', 'teleop.right_hand_joints')], axis=-1))
        training.append(int(array('episode_index')[0]) in train_ids)
    path = assets / cfg.data.repo_id / 'norm_stats.json'
    stats = json.loads(path.read_text())
    report = {}
    for key, chunks in arrays.items():
        train = np.concatenate([x for x, keep in zip(chunks, training) if keep])
        all_values = np.concatenate(chunks)
        q1 = np.array(stats['norm_stats'][key]['q01'])
        q9 = np.array(stats['norm_stats'][key]['q99'])
        collapsed = q9 - q1 < 1e-6
        low, high = train.min(0), train.max(0)
        varying = collapsed & (high - low >= 1e-6)
        constant = collapsed & ~varying
        # Rare but real hand actions: preserve them, expand only degenerate quantile spans.
        q1[varying], q9[varying] = low[varying], high[varying]
        # Truly constant training channels: centered unit scale, reversible at deployment.
        q1[constant], q9[constant] = low[constant] - .5, high[constant] + .5
        normalized = (all_values-q1)/(q9-q1+1e-6)*2-1
        assert np.isfinite(normalized).all() and np.max(np.abs(normalized)) < 100, (key, np.max(abs(normalized)))
        stats['norm_stats'][key]['q01'] = q1.tolist()
        stats['norm_stats'][key]['q99'] = q9.tolist()
        report[key] = {'minmax_fallback_dims': np.where(varying)[0].tolist(), 'constant_centered_dims': np.where(constant)[0].tolist(),
                       'all_frames_normalized_max_abs': float(np.max(abs(normalized))), 'all_frames_normalized_mean_square': float(np.mean(normalized**2))}
    path.write_text(json.dumps(stats, indent=2))
    audit['normalization_repair'] = report
    audit['normalization'] += '; degenerate quantiles use train min/max, true constants centered unit scale; no clipping or frame removal'
    audit_path.write_text(json.dumps(audit, indent=2))
    print('[NORMSAFE_ALL_FRAMES_PASS]', json.dumps(report), flush=True)


if __name__ == '__main__':
    assert '--task' in sys.argv and sys.argv[sys.argv.index('--task')+1] == 'hug'
    base.prepare = prepare
    base.code_snapshot = code_snapshot
    base.main()
