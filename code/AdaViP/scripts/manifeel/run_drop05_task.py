"""Run one node of the eight-task reference-policy and A–D experiment."""
from __future__ import annotations

import argparse
import gc
import json
import os
import signal
from pathlib import Path

import hydra
from omegaconf import OmegaConf
import numpy as np
import torch
from diffusion_policy.common.pytorch_util import dict_apply

from adavip.manifeel.usb_utility_labels import complete_index
from adavip.manifeel.utility_label_store import atomic_json
from scripts.manifeel.generate_usb_utility_labels import check_policy, fingerprint, generate, load_teacher
from scripts.manifeel.train_single_task_teacher import verify_checkpoint
from scripts.manifeel.train_usb_dropout import make_config as dp_config
from scripts.manifeel.train_usb_uvip import initialize, make_config as stage2_config

REFERENCE = {
    'power_plug_insertion': 30, 'nut_bolt_assembly': 200, 'bulb_installation': 150,
    'peg_insertion': 50, 'gear_assembly': 50, 'peg_reorientation': 50,
    'object_search': 50, 'ball_sorting': 100,
}


def publish_teacher(root, task, dataset):
    """Record the exact fixed EMA source, complete-window counts and native provenance."""
    run = root / 'reference'
    epoch = REFERENCE[task]
    path = run / 'checkpoints' / f'epoch{epoch}.ckpt'
    with (run / 'metrics.jsonl').open() as stream:
        startup = next(row for row in map(json.loads, stream) if row['event'] == 'startup')
    complete = json.loads((run / 'COMPLETE.json').read_text())
    if (complete['epoch'], complete['global_step']) != (epoch, epoch * startup['epoch_steps']):
        raise ValueError('DP did not complete the selected reference epoch')
    index = complete_index((dataset, dataset.get_validation_dataset()))
    stat = path.stat()
    spec = {'task': task, 'checkpoint': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
            'dropout': .05, 'epoch': epoch, 'global_step': complete['global_step'],
            'window_counts': np.bincount(index['split'], minlength=2).tolist(), **startup['provenance']}
    atomic_json(root / 'contract.json', {'teachers': {'05': spec}, 'K': 64, 'seed': 20261115})


def label_task(root):
    """Score all complete windows once using the fixed teacher and paired K64 draws."""
    contract = json.loads((root / 'contract.json').read_text())
    spec = contract['teachers']['05']
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    policy, datasets, index = load_teacher(spec, 'cuda:0')
    probe = torch.utils.data.default_collate([datasets[0][int(index[i]['dataset_index'])] for i in (0, 100)])
    check = check_policy(policy, dict_apply(probe, lambda value: value.to('cuda:0')))
    atomic_json(root / 'drop05' / 'preflight.json', check)
    generate(policy, datasets, index, root / 'drop05', fingerprint(contract), [],
             epoch=spec['epoch'], updates=spec['global_step'])


def train(root, task, stage, archive):
    """Start or resume one stage without resetting the reference policy's schedule."""
    out = root / stage
    epoch = REFERENCE[task]
    is_student = stage in ('A', 'B', 'C', 'D')
    if is_student:
        if stage in ('A', 'C'):
            receipt = json.loads((root / 'drop05/COMPLETE.json').read_text())
            if receipt['contract'] != fingerprint(json.loads((root / 'contract.json').read_text())):
                raise ValueError('Utility labels belong to a different teacher')
        cfg = stage2_config(stage, '05', out, archive / stage, root, task_id=task, teacher_rates=('05',),
                            require_labels=stage in ('A', 'C'), stop_epoch=200, save_every=10)
    else:
        cfg = dp_config('paper', .05, out, archive / 'dp' if stage != 'smoke' else None, task_id=task,
                        checkpoint_every_epochs=10, stop_after_epochs=epoch * (2 if stage == 'continue' else 1))
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    if stage == 'reference' and (out / 'COMPLETE.json').exists():
        publish_teacher(root, task, dataset)
        return
    latest = out / 'checkpoints/latest.ckpt'
    if stage != 'smoke' and latest.exists():
        if is_student:
            # The original run name is checked during exact resume.
            cfg.name = OmegaConf.load(out / 'config.yaml').name
        cfg.resume = str(latest)
    elif stage == 'continue':
        cfg.resume = json.loads((root / 'contract.json').read_text())['teachers']['05']['checkpoint']
    workspace = hydra.utils.get_class(cfg._target_)(cfg)
    if is_student and not cfg.resume:
        initialize(workspace)
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda signum, _: workspace.request_stop(signal.Signals(signum).name))
    if stage == 'smoke':
        sample = torch.utils.data.default_collate([dataset[0]])
        workspace.run(dataset, stop_after_steps=40)
        if workspace.stop_reason:
            return
        del workspace
        gc.collect()
        torch.cuda.empty_cache()
        evidence = verify_checkpoint(latest, sample)
        atomic_json(out / 'PASS.json', evidence)
        return
    dataset.load_to_ram(workers=3)
    workspace.run(dataset)
    if stage == 'reference' and not workspace.stop_reason:
        publish_teacher(root, task, dataset)


def main():
    """Execute the stage selected by the independent Slurm job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('task', choices=REFERENCE)
    parser.add_argument('stage', choices=('smoke', 'reference', 'continue', 'drop05', 'A', 'B', 'C', 'D'))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('One allocated H200 required')
    torch.set_num_threads(4)
    root = args.root / args.task
    if args.stage == 'drop05':
        label_task(root)
    else:
        archive = Path('/data/wangzihao/archives/manifeel_drop05') / args.root.name / args.task
        train(root, args.task, args.stage, archive)


if __name__ == '__main__':
    main()
