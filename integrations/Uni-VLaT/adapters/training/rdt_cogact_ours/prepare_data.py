"""Audit every Sweep episode and freeze the shared RDT/CogACT training contract.

This does NOT start training. Hand dimensions are compatibility padding, not
evidence of physical hands. Model-shape adaptations require separate verification.
"""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from .no_hands import neutralize_hand_placeholders

STATE_ORDER = ('left_leg', 'right_leg', 'waist', 'left_arm', 'right_arm', 'left_hand', 'right_hand', 'projected_gravity')
PROMPT = 'Use your forearm to sweep all objects across the blue divider from one side of the table to the other.'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def prepare(dataset, reference, out, task='sweep'):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty output directory; existing audit results are preserved.')
    if dataset.resolve() == out.resolve() or dataset.resolve() in out.resolve().parents:
        raise ValueError('Audit output must be outside the dataset directory.')
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((dataset / 'meta/info.json').read_text())
    modality = json.loads((dataset / 'meta/modality.json').read_text())
    tasks = [json.loads(x) for x in (dataset / 'meta/tasks.jsonl').read_text().splitlines()]
    specs = {
        'sweep': (PROMPT, (56, 72301)),
        'back_push_walk': ('Walk forward while you feel continuous contact or pushing on your back, and stop when the contact is released.', (63, 54405)),
        'hug': ('Walk up to the person, gently hug them, hold briefly, and release.', (62, 44531)),
        'basket_loading': ('Hold the basket steady while the person loads objects into it.', (56, 69004)),
        'composed': ('Sweep the garbage from the high table into the storage box on the adjacent lower table using your forearm. Then pick up the box by hugging it with both arms, carry it to the black trash bin, and throw the entire box into the bin.', (52, 139156)),
    }
    prompt, expected = specs[task]
    assert tasks == [{'task_index': 0, 'task': prompt}], tasks
    assert (info['total_episodes'],info['total_frames']) == expected and info['fps'] == 50
    files = sorted((dataset / 'data').rglob('*.parquet'))
    assert len(files) == expected[0]
    ids = np.arange(len(files))
    np.random.default_rng(42).shuffle(ids)
    val = set(ids[:round(len(files) * .05)].tolist())
    audit, states, actions, manifest = [], [], [], {}
    for eid, p in enumerate(files):
        table = pq.read_table(p)
        def array(k):
            a = np.asarray(table[k].to_pylist(), dtype=np.float32)
            assert np.isfinite(a).all(), (p, k)
            return a
        assert np.all(array('episode_index') == eid) and np.all(array('task_index') == 0)
        ts = array('timestamp')
        assert np.all(np.diff(ts) > 0)
        parts = []
        for name in STATE_ORDER:
            spec = modality['state'][name]
            parts.append(array(spec.get('original_key', 'observation.state'))[:, spec['start']:spec['end']])
        state = np.concatenate(parts, -1)
        action = np.concatenate([array(k) for k in ('action.motion_token', 'teleop.left_hand_joints', 'teleop.right_hand_joints')], -1)
        assert state.shape == (len(table), 46) and action.shape == (len(table), 78)
        hand_counts = {'state_nonzero_values': 0, 'action_nonzero_values': 0}
        if task in ('hug', 'basket_loading', 'composed'):
            state, action, hand_counts = neutralize_hand_placeholders(state, action)
        assert np.all(action[:, 64:] == 0), (p, 'nonzero hand placeholder')
        assert np.all(state[:, 29:43] == 0), (p, 'nonzero hand state placeholder')
        tactile = {k: array('observation.tactile_' + k) for k in ('vest', 'left_arm', 'right_arm')}
        for k, a in tactile.items():
            assert a.shape == (len(table), 256) and np.all((a >= 0) & (a <= 255) & (a == np.round(a))), (p, k)
        if task in ('basket_loading', 'composed'):
            assert float(np.diff(ts).max()) < .021, (p, 'timestamp gap')
            for sleeve in ('left_arm', 'right_arm'):
                assert np.any(tactile[sleeve] > 2), (p, sleeve, 'no valid sleeve signal')
        if task == 'back_push_walk':
            ref = json.loads(reference.read_text())
            ref = ref.get('tactile_preprocessing', ref)
            back = tactile['vest'][:, ref['tactile_valid_idx'][48:88]]
            assert np.any(back > ref['tactile_deadband']), (p, 'entire back signal below deadband')
        videos = {}
        for key in modality['video'].values():
            key = key['original_key']
            v = dataset / info['video_path'].format(episode_chunk=eid // info['chunks_size'], episode_index=eid, video_key=key)
            count = 0
            with av.open(str(v)) as container:
                for frame in container.decode(video=0):
                    assert frame.width > 0 and frame.height > 0
                    count += 1
            assert count == len(table), (v, count, len(table))
            videos[key] = count
        if eid not in val:
            states.append(state.astype(np.float64)); actions.append(action.astype(np.float64))
        audit.append({'episode': eid, 'frames': len(table), 'split': 'val' if eid in val else 'train',
                      'neutralized_hand_placeholders': hand_counts,
                      'max_timestamp_gap': float(np.diff(ts).max()), 'video_decoded_frames': videos,
                      'tactile': {k: {'all_zero': not np.any(a), 'max': float(a.max()), 'nonzero_fraction': float(np.mean(a != 0))}
                                  for k, a in tactile.items()}})
        print('[EPISODE_PASS]', eid, len(table), flush=True)
    assert sum(a['frames'] for a in audit) == info['total_frames']
    for p in sorted(dataset.rglob('*')):
        if p.is_file() and p.suffix in {'.parquet', '.mp4', '.json', '.jsonl'}:
            manifest[str(p.relative_to(dataset))] = {'bytes': p.stat().st_size, 'sha256': digest(p)}
    stats = {}
    for name, chunks in [('state', states), ('actions', actions)]:
        a = np.concatenate(chunks)
        stats[name] = {k: v.tolist() for k, v in {'mean': a.mean(0), 'std': a.std(0), 'q01': np.quantile(a,.01,axis=0), 'q99': np.quantile(a,.99,axis=0)}.items()}
    config = json.loads(reference.read_text())
    config = config.get('tactile_preprocessing', config)
    tactile_keys = ('tactile_valid_idx', 'tactile_region_sizes', 'tactile_region_scales', 'tactile_region_mask',
                    'tactile_deadband', 'tactile_representation', 'tactile_circular_axis', 'tactile_axial_top_k',
                    'tactile_axial_shift_max', 'tactile_device_dropout_prob', 'tactile_axial_encoder_type')
    tactile = {k: config[k] for k in tactile_keys}
    if task == 'sweep':
        assert tactile['tactile_region_mask'] == [1.,1.,1.,1.,1.,1.,0.,1.]
        assert tactile['tactile_representation'] == 'vest_right_axial_profile'
        assert tactile['tactile_circular_axis'] == 'cols'
    elif task == 'back_push_walk':
        assert tactile['tactile_region_mask'] == [0.,1.,0.,0.,0.,0.,0.,0.]
        assert tactile['tactile_representation'] == 'vest_back_global_profile'
    elif task in ('hug', 'basket_loading', 'composed'):
        assert tactile['tactile_region_mask'] == [1.] * 8
        assert tactile['tactile_representation'] == 'vest_bilateral_axial_profile'
        assert tactile['tactile_circular_axis'] == 'cols'
        assert tactile['tactile_axial_encoder_type'] == 'cnn1d'
    contract = {
        'status': 'DATA_AUDITED_ADAPTER_AND_PRETRAINED_LOAD_NOT_YET_VERIFIED',
        'task': task, 'backbones': ['RDT-1B', 'CogACT-Base'], 'method': 'ours',
        'dataset': dataset.name, 'prompt': prompt, 'fps': 50,
        'physical_hands_installed': False, 'state_dim': 46, 'action_dim': 78, 'executed_motion_dim': 64,
        'hand_action_slice': [64,78], 'hand_placeholder_value': 0.0,
        'neutralize_hand_placeholders': task in ('hug', 'basket_loading', 'composed'),
        'hand_policy': 'retain previous SONIC training interface; no added physical hand controller',
        'state_order': STATE_ORDER, 'action_order': ['motion_token','left_hand_joints','right_hand_joints'],
        'action_horizon': 40, 'tactile_history_offsets': [-3,-2,-1,0], 'future_offsets': [1,2,3,4],
        'future_input_policy': 'targets only; never concatenate future observations into policy context',
        'predictor_source': 'post_dit_tactile_tokens', 'temporal': True,
        'prediction_targets': {'tactile':'absolute','state':'absolute','vision':'absolute'},
        'target_note': 'latest cross-backbone instruction: ALL absolute; not GR00T mixed-target ablation',
        'lambda_tactile': .05, 'lambda_state': .005, 'lambda_vision': .005, 'ema_decay': .99,
        'auxiliary_loss': 'cosine direction + smooth_l1 latent norm; beta=1',
        'seed': 42, 'global_batch_size': 64, 'max_steps': 50000, 'save_interval': 5000,
        'val_episode_ids': sorted(val), 'normalization': 'train episodes only; per-dimension mean/std; epsilon=1e-6',
        'tactile_preprocessing': tactile,
        'preprocessing_reference': {'path': str(reference.resolve()), 'sha256': digest(reference)},
        'preprocessing_reference_scope': 'preprocessing only, not evidence that this is the historically tested main-table weight',
        'wandb_entity': None, 'wandb_project': 'univlat',
        'launch_gate': ['data SHA256 match','official pretrained load audit','resolved model config assertions',
                        'real batch finite backward and parameter update','future leakage regression',
                        'checkpoint reload/inference test','same-world-size distributed smoke test'],
    }
    def encode(x):
        if isinstance(x, np.bool_): return bool(x)
        raise TypeError(type(x))
    for name, value in [('dataset_audit.json',audit), ('dataset_manifest.json',manifest), ('norm_stats.json',stats), ('training_contract.json',contract)]:
        (out / name).write_text(json.dumps(value,indent=2,default=encode))
    print('[DATA_AUDIT_COMPLETE]', out, flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True); p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--task',choices=['sweep','back_push_walk','hug','basket_loading','composed'],default='sweep')
    a=p.parse_args(); prepare(a.dataset,a.reference,a.out,a.task)
