"""Train matched USB UVIP A--F cells after a same-source real-data preflight."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import signal

import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from adavip.manifeel.usb_uvip import USBUVIPWorkspace
from scripts.manifeel.train_single_task_teacher import make_config as base_config

LABELS = Path('/data/wangzihao/experiments/manifeel/usb_paper_e100_utility_k64_20261115')


def make_config(variant, rate, output, archive=None, labels_root=LABELS, *, task_id='usb_insertion',
                teacher_rates=('05', '20'), require_labels=True, stop_epoch=200, save_every=20):
    """Build the user's E1000 schedule/E200 stop/20-epoch retention contract."""
    if variant not in ('A','B','C','D','E','F') or rate not in ('05','20'):
        raise ValueError('Only requested A--F and dropout05/20 are allowed')
    contract = json.loads((labels_root/'contract.json').read_text())
    teacher = contract['teachers'][rate]
    cfg = base_config(task_id, teacher.get('sensor_layout', 'two'), False, output)
    cfg._target_ = 'adavip.manifeel.usb_uvip.USBUVIPWorkspace'
    cfg.name = f'usb_uvip_{variant}_teacher{rate}_b8_e1000_stop200'
    cfg.policy._target_ = 'adavip.manifeel.usb_uvip.USBUVIPPolicy'
    cfg.policy.obs_encoder._target_ = 'adavip.manifeel.usb_uvip.USBUVIPEncoder'
    cfg.policy.obs_encoder.variant = variant
    samples = []
    for source in teacher_rates if require_labels else ():
        directory = labels_root/f'drop{source}'
        index = np.load(directory/'window_index.npy')
        samples.append(np.load(directory/'utility.npy')[index['split'] == 0])
    values = np.concatenate(samples) if samples else np.ones((1, 2))
    rms = np.sqrt(np.mean(values**2, axis=0))
    # A zero-only target stays zero when divided by a unit scale.
    rms = np.where(np.all(values == 0, axis=0), 1., rms)
    if not np.all(np.isfinite(rms) & (rms > 0)):
        raise ValueError('Invalid pooled training label RMS')
    cfg.policy.utility_rms = rms.tolist()
    cfg.policy.utility_weight = .05
    cfg.task.dataset._target_ = 'adavip.manifeel.usb_uvip.USBUVIPDataset'
    if require_labels and not (labels_root/f'drop{rate}'/'COMPLETE.json').is_file():
        raise ValueError('Label generation is incomplete')
    if not require_labels and variant not in ('B', 'D', 'E'):
        raise ValueError('This variant requires utility supervision')
    cfg.task.dataset.labels = str(labels_root/f'drop{rate}') if require_labels else None
    cfg.uvip = {'variant': variant, 'teacher_rate': rate,
                'teacher': teacher, 'utility_warmup_epochs': int(variant in 'ACF'),
                'label_contract': hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
                'utility_scale': 'pooled training-only RMS of dropout05 and dropout20; same scale for all cells',
                'initialization': 'EMA ResNet tensors only; all other weights and optimizer/scheduler fresh'}
    if teacher_rates != ('05', '20'):
        cfg.name = f'{task_id}_uvip_{variant}_teacher{rate}_b8_e1000_stop{stop_epoch}'
        cfg.uvip.utility_scale = 'task-specific training-only RMS, drop05' if require_labels else 'unused'
    cfg.training.num_epochs = 1000
    cfg.runtime.stop_after_epochs = stop_epoch
    cfg.runtime.checkpoint_every_epochs = save_every
    cfg.runtime.checkpoint_every_steps = 0
    cfg.runtime.checkpoint_first_step = False
    cfg.runtime.validate_every = 0
    cfg.runtime.archive_dir = str(archive) if archive else None
    return cfg


def initialize(workspace):
    """Load only teacher EMA ResNets, preserving fresh heads and RNG."""
    spec = workspace.cfg.uvip.teacher
    path = Path(spec.checkpoint)
    if path.stat().st_size != spec.bytes or path.stat().st_mtime_ns != spec.mtime_ns:
        raise ValueError('Teacher checkpoint changed')
    payload = torch.load(path, map_location='cpu', pickle_module=dill)
    if (dill.loads(payload['pickles']['epoch']), dill.loads(payload['pickles']['global_step'])) != (spec.get('epoch', 100), spec.get('global_step', 68700)):
        raise ValueError('Wrong teacher checkpoint')
    if payload['cfg'].task.name != workspace.cfg.task.name:
        raise ValueError('Teacher belongs to a different task')
    before = hashlib.sha256()
    for p in workspace.model.model.parameters():
        before.update(p.detach().numpy().tobytes())
    copied = workspace.model.initialize_resnets(payload['state_dicts']['ema_model'])
    after = hashlib.sha256()
    for p in workspace.model.model.parameters():
        after.update(p.detach().numpy().tobytes())
    assert before.hexdigest() == after.hexdigest()
    workspace.ema_model.load_state_dict(workspace.model.state_dict(), strict=True)
    workspace.log('resnet_initialized', teacher=str(path), copied_tensors=len(copied),
                  fresh_action_sha256=after.hexdigest(), optimizer_entries=len(workspace.optimizer.state))
    del payload
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=list('ABCDEF'), required=True)
    parser.add_argument('--rate', choices=('05','20'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gate', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = make_config(args.variant, args.rate, args.output, args.archive)
    source_sha = hashlib.sha256(Path('source.sha256').read_bytes()).hexdigest()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('One allocated H200 required')
    if not args.smoke:
        gate = json.loads((args.gate/'PASS.json').read_text())
        assert gate['source_sha256'] == source_sha and gate['variant'] == args.variant and gate['rate'] == args.rate
        assert gate['passed']
    latest = args.output/'checkpoints/latest.ckpt'
    if latest.exists() and not args.smoke:
        cfg.resume = str(latest)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    workspace = USBUVIPWorkspace(cfg)
    if not cfg.resume:
        initialize(workspace)
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _: workspace.request_stop(signal.Signals(signum).name))
    if args.smoke:
        # Small repeated subset exercises the warmup boundary without shortening its epoch count.
        dataset.rows = dataset.rows[:160]
        cfg.runtime.stop_after_epochs = 2
        cfg.runtime.checkpoint_every_epochs = 1
        workspace.run(dataset)
        if workspace.stop_reason:
            raise RuntimeError('Interrupted smoke')
        payload = torch.load(latest, map_location='cpu', pickle_module=dill)
        restored = hydra.utils.instantiate(cfg.policy)
        restored.load_state_dict(payload['state_dicts']['ema_model'], strict=True)
        restored.eval().to('cuda:0')
        restored.num_inference_steps = 2
        batch = torch.utils.data.default_collate([dataset[0]])
        obs = {k: v.to('cuda:0') for k,v in batch['obs'].items()}
        with torch.no_grad():
            action = restored.predict_action(obs)['action']
        assert action.shape == (1,8,6) and torch.isfinite(action).all()
        assert workspace.global_step == 40 and workspace.epoch == 2
        (args.output/'PASS.json').write_text(json.dumps({'passed': True, 'source_sha256': source_sha,
            'variant': args.variant, 'rate': args.rate, 'optimizer_steps': workspace.global_step,
            'warmup_epochs': cfg.uvip.utility_warmup_epochs, 'portable_ema_action_shape': list(action.shape)})+'\n')
    else:
        dataset.load_to_ram(workers=3)
        workspace.run(dataset)


if __name__ == '__main__':
    main()
