"""Generate or preflight the four fixed E100 USB paper-input utility archives."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from adavip.manifeel.full_sensor_workspace import normalizer_fingerprint
from adavip.manifeel.usb_utility_labels import (
    CONDITIONS, DIMENSIONS, aggregate, complete_index, conditionings, modality_keys, score, shared_draws,
)
from adavip.manifeel.utility_label_store import atomic_json, file_hash
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy


class Windows(Dataset):
    def __init__(self, datasets, index):
        self.datasets, self.index = datasets, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, position):
        row = self.index[position]
        return self.datasets[int(row['split'])][int(row['dataset_index'])]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_teacher(spec, device):
    path = Path(spec['checkpoint'])
    stat = path.stat()
    if stat.st_size != spec['bytes'] or stat.st_mtime_ns != spec['mtime_ns']:
        raise ValueError('Checkpoint file changed since submission')
    payload = torch.load(path, map_location='cpu', pickle_module=dill)
    epoch, step = (dill.loads(payload['pickles'][key]) for key in ('epoch', 'global_step'))
    if (epoch, step) != (spec.get('epoch', 100), spec.get('global_step', 68700)):
        raise ValueError(f'Wrong checkpoint epoch/update: {epoch}/{step}')
    cfg = payload['cfg']
    if cfg.task.name != spec.get('task', 'usb_insertion'):
        raise ValueError('Wrong teacher task')
    if (cfg.policy.dropout_probability != spec['dropout']
            or cfg.policy._target_ != 'adavip.manifeel.usb_dropout.USBDropoutPolicy'):
        raise ValueError('Wrong teacher architecture/dropout')
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(payload['state_dicts']['ema_model'], strict=True)
    del payload
    gc.collect()
    policy.eval().requires_grad_(False).to(device)
    if normalizer_fingerprint(policy.normalizer) != spec['normalizer_sha256']:
        raise ValueError('Checkpoint normalizer differs from submitted shared normalizer')
    if policy.noise_scheduler.config.num_train_timesteps != 100:
        raise ValueError('Expected DDPM100')
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    if fingerprint(dataset.manifest) != spec['dataset_sha256']:
        raise ValueError('Dataset manifest changed')
    datasets = (dataset, dataset.get_validation_dataset())
    index = complete_index(datasets)
    if tuple(np.bincount(index['split'])) != tuple(spec.get('window_counts', (5098, 128))):
        raise ValueError('Unexpected complete-window coverage')
    return policy, datasets, index


@torch.inference_mode()
def check_policy(policy, batch):
    """Compare feature masks and per-window MSE against independent native loss calls."""
    cond = conditionings(policy, batch['obs'])
    encoder = policy.obs_encoder
    normalized = policy.normalizer.normalize(batch['obs'])
    flat = {key: value[:, :2].flatten(0, 1) for key, value in normalized.items()}
    names = ('full', *modality_keys(policy))
    for c, name in enumerate(names):
        encoder.presence = policy.condition_presence[policy.condition_names.index(name)].expand(
            len(batch['action']) * 2, -1)
        try:
            native = encoder(flat).reshape(len(batch['action']), -1)
        finally:
            encoder.presence = None
        torch.testing.assert_close(cond[c], native, rtol=0, atol=0)
        torch.testing.assert_close(cond[c].reshape(-1, 2, 1031)[:, :, -7:],
                                   cond[0].reshape(-1, 2, 1031)[:, :, -7:], rtol=0, atol=0)
    errors = []
    for row in range(len(batch['action'])):
        one = dict_apply(batch, lambda x: x[row:row + 1])
        torch.manual_seed(91000 + row)
        eps = torch.randn(one['action'].shape, device=one['action'].device)
        times = torch.randint(0, 100, (1,), device=eps.device)
        actual = score(policy, one, cond[:, row:row + 1], times.cpu().numpy()[:, None],
                       eps.cpu().numpy()[:, None], chunk=1)[0, 0]
        for c, name in enumerate(names):
            torch.manual_seed(91000 + row)
            encoder.presence = policy.condition_presence[policy.condition_names.index(name)].expand(2, -1)
            try:
                expected = float(DiffusionUnetImagePolicy.compute_loss(policy, one))
            finally:
                encoder.presence = None
            np.testing.assert_allclose(actual[c], expected, rtol=5e-5, atol=1e-7)
            errors.append(abs(float(actual[c]) - expected))
    steps, noise = shared_draws(np.arange(len(batch['action'])), action_dim=policy.action_dim)
    # Two independent batching routes for all64 draws on two real windows.
    fast = score(policy, batch, cond, steps, noise, chunk=64)
    reference = score(policy, batch, cond, steps, noise, chunk=1)
    np.testing.assert_allclose(fast, reference, rtol=5e-5, atol=1e-7)
    assert np.ptp(fast[:, :, 0], axis=0).max() > 0
    assert all(not p.requires_grad and p.grad is None for p in policy.parameters())
    return {'native_per_window_max_abs_error': max(errors),
            'batching_max_abs_error': float(np.abs(fast-reference).max()),
            'feature_masks_exact': True, 'state_preserved': True, 'draws_checked': 64}


def read_shard(path, contract, expected_index, action_dim=6):
    marker = path.with_suffix('.json')
    if not marker.exists():
        return None
    receipt = json.loads(marker.read_text())
    if receipt['contract'] != contract or file_hash(path) != receipt['sha256']:
        raise ValueError('Invalid committed shard')
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    np.testing.assert_array_equal(arrays['index'], expected_index)
    times, noise = shared_draws(expected_index['window_id'], action_dim=action_dim)
    np.testing.assert_array_equal(arrays['timesteps'], times)
    np.testing.assert_array_equal(arrays['noise'], noise)
    for key, value in aggregate(arrays['losses'], times).items():
        np.testing.assert_allclose(arrays[key], value, rtol=1e-12, atol=1e-14)
    return arrays


def generate(policy, datasets, index, root, contract, stopping, *, epoch=100, updates=68700,
             encode=conditionings, mask_description='zero512D post-ResNet image blocks across both frames; state retained',
             normalization='inherited whole-store official normalizer; raw signed utility'):
    (root/'shards').mkdir(parents=True, exist_ok=True)
    manifest = {'contract': contract, 'conditions': CONDITIONS, 'dimensions': DIMENSIONS,
                'weights': 'ema', 'epoch': epoch, 'updates': updates, 'counts': np.bincount(index['split']).tolist(),
                'definition': f'paired masked-minus-full epsilon MSE over16x{policy.action_dim}; weighted uniform t',
                'mask': mask_description,
                'normalization': normalization}
    if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError('Resume manifest mismatch')
    atomic_json(root/'manifest.json', manifest)
    np.save(root/'window_index.npy', index)
    width = 32
    # Reuse committed shards only after validating contents and deterministic draws.
    ranges = [(a, min(a+width, len(index))) for a in range(0, len(index), width)]
    first = len(index)
    for start, stop in ranges:
        if read_shard(root/'shards'/f'{start:06d}_{stop:06d}.npz', contract, index[start:stop], policy.action_dim) is None:
            first = start
            break
    loader = DataLoader(Windows(datasets, index[first:]), batch_size=width, shuffle=False,
                        num_workers=2, pin_memory=True, persistent_workers=False,
                        generator=torch.Generator().manual_seed(700042))
    started = time.time()
    for start, cpu_batch in zip(range(first, len(index), width), loader):
        stop = min(start+width, len(index))
        if stopping or Path(os.environ['ADAVIP_STOP_FILE']).exists():
            atomic_json(root/'SAFE_STOP.json', {'next_window': start})
            return False
        path = root/'shards'/f'{start:06d}_{stop:06d}.npz'
        if read_shard(path, contract, index[start:stop], policy.action_dim) is not None:
            continue
        steps, noise = shared_draws(index['window_id'][start:stop], action_dim=policy.action_dim)
        losses = []
        for offset in range(0, stop-start, 4):
            batch = dict_apply(cpu_batch, lambda x: x[offset:offset+4].to('cuda:0'))
            conditions = encode(policy, batch['obs'])
            losses.append(score(policy, batch, conditions, steps[offset:offset+4], noise[offset:offset+4]))
        losses = np.concatenate(losses)
        arrays = {'index': index[start:stop], 'timesteps': steps, 'noise': noise,
                  'losses': losses, **aggregate(losses, steps)}
        with path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        path.with_suffix('.partial').replace(path)
        atomic_json(path.with_suffix('.json'), {'contract': contract, 'sha256': file_hash(path)})
        progress = {'completed_windows': stop, 'total_windows': len(index),
                    'seconds': time.time()-started, 'windows_per_second': (stop-first)/(time.time()-started)}
        atomic_json(root/'progress.json', progress)
        print(json.dumps(progress), flush=True)
    combined = {key: [] for key in ('utility', 'weighted_losses', 'utility_variance', 'k32_utility')}
    for start, stop in ranges:
        arrays = read_shard(root/'shards'/f'{start:06d}_{stop:06d}.npz', contract, index[start:stop], policy.action_dim)
        if arrays is None:
            raise RuntimeError('Incomplete shards')
        for key in combined:
            combined[key].append(arrays[key])
    for key, parts in combined.items():
        np.save(root/f'{key}.npy', np.concatenate(parts))
    atomic_json(root/'COMPLETE.json', {'contract': contract, 'windows': len(index),
                'files': {f'{key}.npy': file_hash(root/f'{key}.npy') for key in (*combined, 'window_index')},
                'all_shards_verified': True})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--mode', choices=('preflight', 'generate'), required=True)
    parser.add_argument('--rate', choices=('00', '05', '10', '20'))
    args = parser.parse_args()
    cfg = json.loads((args.experiment/'contract.json').read_text())
    contract = fingerprint(cfg)
    if file_hash(args.experiment/'source/source.sha256') != cfg['source_sha256']:
        raise ValueError('Frozen source manifest changed')
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('One allocated H200 is required')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _: stopping.append(signum))
    if args.mode == 'generate':
        gate = json.loads((args.experiment/'preflight/PASS.json').read_text())
        if gate['contract'] != contract or not gate['passed']:
            raise ValueError('Missing matching successful preflight')
    records = []
    reference_index = None
    for rate in (('00', '05', '10', '20') if args.mode == 'preflight' else (args.rate,)):
        policy, datasets, index = load_teacher(cfg['teachers'][rate], 'cuda:0')
        if reference_index is not None:
            np.testing.assert_array_equal(index, reference_index)
        reference_index = index
        probe = torch.utils.data.default_collate([datasets[0][int(index[i]['dataset_index'])] for i in (0, 100)])
        probe = dict_apply(probe, lambda x: x.to('cuda:0'))
        check = check_policy(policy, probe)
        record = {'rate': rate, 'normalizer': normalizer_fingerprint(policy.normalizer), **check}
        records.append(record)
        print(json.dumps({'event': 'preflight_pass', **record}), flush=True)
        if args.mode == 'generate':
            root = args.experiment/f'drop{rate}'
            atomic_json(root/'preflight.json', record)
            generate(policy, datasets, index, root, contract, stopping)
            if normalizer_fingerprint(policy.normalizer) != cfg['teachers'][rate]['normalizer_sha256']:
                raise ValueError('Normalizer changed')
        del policy, datasets, probe
        gc.collect()
        torch.cuda.empty_cache()
        if stopping or Path(os.environ['ADAVIP_STOP_FILE']).exists():
            return
    if args.mode == 'preflight':
        atomic_json(args.experiment/'preflight/PASS.json', {'contract': contract, 'passed': True,
                    'records': records, 'gpu': torch.cuda.get_device_name(0)})


if __name__ == '__main__':
    main()
