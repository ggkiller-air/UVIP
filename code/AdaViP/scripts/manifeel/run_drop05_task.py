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
from adavip.manifeel.full_sensor_workspace import normalizer_fingerprint
from adavip.manifeel.utility_label_store import atomic_json
from scripts.manifeel.generate_usb_utility_labels import check_policy, fingerprint, generate, load_teacher
from scripts.manifeel.train_single_task_teacher import verify_checkpoint
from scripts.manifeel.train_usb_dropout import BALL_LAYOUTS, make_config as dp_config
from scripts.manifeel.train_usb_uvip import initialize, make_config as stage2_config

REFERENCE = {
    'power_plug_insertion': 30, 'nut_bolt_assembly': 200, 'bulb_installation': 150,
    'peg_insertion': 50, 'gear_assembly': 50, 'peg_reorientation': 50,
    'object_search': 50, 'ball_sorting': 100,
}
BALL_FUSION_RUNS = ('attention_fresh', 'direct_fresh', 'direct_teacher', 'attention_teacher')


def student_config(root, task, stage, archive):
    """Bind each single-task student to its teacher, labels and architecture."""
    joint = stage in BALL_FUSION_RUNS
    if joint and task != 'ball_sorting':
        raise ValueError('Fusion warmup series is defined for Ball Sorting')
    variant = 'A' if joint else stage
    supervised = variant in ('A', 'C')
    if supervised:
        receipt = json.loads((root / 'drop05/COMPLETE.json').read_text())
        if receipt['contract'] != fingerprint(json.loads((root / 'contract.json').read_text())):
            raise ValueError('Utility labels belong to a different teacher')
    cfg = stage2_config(variant, '05', root / stage, archive / stage, root, task_id=task,
                        teacher_rates=('05',), require_labels=supervised, stop_epoch=200, save_every=10)
    if joint:
        cfg.name = f'ball_sorting_{stage}_fusion_warmup_b8'
        cfg.policy.warmup_fusion = True
        cfg.policy.obs_encoder.direct_condition = stage in ('direct_fresh', 'direct_teacher')
        cfg.uvip.inherit_unet = stage in ('direct_teacher', 'attention_teacher')
        if cfg.uvip.inherit_unet:
            cfg.uvip.initialization = 'EMA ResNets and complete action U-Net; fresh optimizer and scheduler'
        if stage == 'attention_teacher':
            module = 'adavip.manifeel.ball_attention_teacher'
            cfg._target_ = module + '.TeacherAttentionWorkspace'
            cfg.policy._target_ = module + '.TeacherAttentionPolicy'
            cfg.policy.obs_encoder._target_ = module + '.TeacherAttentionEncoder'
            cfg.uvip.alignment = 'E1 utility SmoothL1 + native condition MSE with unit weights'
    return cfg


@torch.no_grad()
def initialize_direct(workspace, dataset):
    """Check native features and the transferred denoiser on shared real windows."""
    spec = workspace.cfg.uvip.teacher
    with torch.random.fork_rng(devices=[]):
        teacher, _, _ = load_teacher(spec, 'cpu')
        student = workspace.model
        student.initialize_resnets(teacher.state_dict())
        if workspace.cfg.uvip.inherit_unet:
            student.model.load_state_dict(teacher.model.state_dict(), strict=True)
        workspace.ema_model.load_state_dict(student.state_dict(), strict=True)
        if normalizer_fingerprint(dataset.get_normalizer()) != spec.normalizer_sha256:
            raise ValueError('Stage 2 and teacher normalizers differ')
        batch = torch.utils.data.default_collate([dataset[0], dataset[len(dataset) // 2]])
        obs = teacher.normalizer.normalize(batch['obs'])
        native = teacher.obs_encoder({k: v.flatten(0, 1) for k, v in obs.items()}).reshape(len(batch['action']), -1)
        projected_attention = not student.obs_encoder.direct_condition
        if projected_attention:
            projected, _, condition = student.obs_encoder.alignment_features(obs)
            if projected.shape != native.shape or not torch.isfinite(projected).all():
                raise ValueError('Invalid initial attention projection')
        else:
            condition, _ = student.obs_encoder.encode_with_utility(obs)
        if native.shape != (len(batch['action']), 2062):
            raise ValueError('Unexpected Ball Sorting condition')
        torch.testing.assert_close(condition, native, rtol=1e-5, atol=1e-6)
        errors = {'condition_max_abs': float((condition - native).abs().max())}
        if workspace.cfg.uvip.inherit_unet:
            noisy = torch.randn_like(batch['action'])
            time = torch.tensor([17, 73])
            expected = teacher.model(noisy, time, global_cond=native)
            actual = student.model(noisy, time, global_cond=condition)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            errors['epsilon_max_abs'] = float((actual - expected).abs().max())
        event = 'attention_teacher_initialized' if projected_attention else 'direct_initialized'
        workspace.log(event, teacher=spec.checkpoint,
                      inherit_unet=workspace.cfg.uvip.inherit_unet, **errors)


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


def train(root, task, stage, archive, layout="paper"):
    """Start or resume one stage without resetting the reference policy's schedule."""
    out = root / stage
    epoch = REFERENCE[task]
    is_student = stage in ('A', 'B', 'C', 'D', *BALL_FUSION_RUNS)
    if is_student:
        cfg = student_config(root, task, stage, archive)
    elif layout in BALL_LAYOUTS:
        cfg = dp_config(layout, .05, out, archive / layout if stage != 'smoke' else None,
                        task_id=task, checkpoint_every_epochs=50, stop_after_epochs=600)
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
        if workspace.model.obs_encoder.direct_condition or stage == 'attention_teacher':
            initialize_direct(workspace, dataset)
        else:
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
    parser.add_argument('stage', choices=('smoke', 'reference', 'continue', 'drop05', 'A', 'B', 'C', 'D',
                                          *BALL_FUSION_RUNS, *BALL_LAYOUTS))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('One allocated H200 required')
    torch.set_num_threads(4)
    root = args.root / args.task
    if args.stage == 'drop05':
        label_task(root)
    else:
        archive = Path('/data/wangzihao/archives/manifeel_drop05') / args.root.name / args.task
        if args.stage in BALL_LAYOUTS:
            out = root / args.stage
            smoke = out / 'smoke'
            smoke.mkdir(parents=True, exist_ok=True)
            if not (smoke / 'PASS.json').is_file():
                train(out, args.task, 'smoke', archive, layout=args.stage)
                if not (smoke / 'PASS.json').is_file():
                    return
            train(root, args.task, args.stage, archive, layout=args.stage)
        else:
            train(root, args.task, args.stage, archive)


if __name__ == '__main__':
    main()
