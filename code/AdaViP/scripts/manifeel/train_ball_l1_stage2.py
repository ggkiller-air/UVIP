"""Launch the matched E300 Ball Sorting Stage 2 experiments or resume their rolling snapshots."""
import argparse
import gc
import json
import os
import signal
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from adavip.manifeel.usb_uvip import USBUVIPWorkspace
from adavip.manifeel.utility_label_store import atomic_json
from scripts.manifeel.ball_l1_stage2_labels import load_teacher
from scripts.manifeel.train_single_task_teacher import make_config


def configure(root, mode, teacher_cfg):
    out = root / mode
    cfg = make_config('ball_sorting', 'five', False, out)
    cfg.name = f'ball_sorting_l1_e300_{mode}_b8'
    cfg._target_ = 'adavip.manifeel.usb_uvip.USBUVIPWorkspace'
    cfg.shape_meta = teacher_cfg.shape_meta
    cfg.task.env_runner = teacher_cfg.task.env_runner
    cfg.task.dataset.shape_meta = teacher_cfg.shape_meta
    cfg.policy.shape_meta = teacher_cfg.shape_meta
    cfg.policy._target_ = 'adavip.manifeel.ball_l1_stage2.BallStage2Policy'
    cfg.policy.obs_encoder = teacher_cfg.policy.obs_encoder.copy()
    cfg.policy.obs_encoder._target_ = 'adavip.manifeel.ball_l1_stage2.BallStage2Encoder'
    cfg.policy.obs_encoder.path_type = mode
    labels = root / 'labels'
    receipt = json.loads((labels / 'COMPLETE.json').read_text())
    cfg.task.dataset._target_ = 'adavip.manifeel.ball_l1_stage2.BallStage2Dataset'
    cfg.task.dataset.normalizer_path = str(out / 'normalizer.pt')
    cfg.task.dataset.labels = str(labels)
    index = np.load(labels / 'window_index.npy')
    targets = np.load(labels / 'utility.npy')[index['split'] == 0]
    rms = np.sqrt((targets**2).mean(axis=0))
    cfg.policy.utility_rms = np.where(np.all(targets == 0, axis=0), 1., rms).tolist()
    cfg.policy.utility_weight = .05
    cfg.policy.warmup_fusion = True
    cfg.uvip = dict(utility_warmup_epochs=1, inherit_unet=(mode == 'direct_teacher'),
                    teacher=json.loads((root / 'teacher.json').read_text()), label_contract=receipt['contract'])
    cfg.training.num_epochs = 1000
    cfg.runtime.stop_after_epochs = 200
    cfg.runtime.checkpoint_every_epochs = 10
    cfg.runtime.checkpoint_every_steps = 545
    cfg.runtime.checkpoint_first_step = True
    cfg.runtime.validate_every = 0
    cfg.runtime.archive_dir = str(Path('/data/wangzihao/archives/manifeel_l1') / root.name / mode)
    return cfg


def initialize(workspace, teacher, batch):
    student = workspace.model
    enc = student.obs_encoder
    expected = teacher.obs_encoder.state_dict()
    missing, extra = enc.load_state_dict(expected, strict=False)
    assert not extra and all(key.split('.')[0] in {
        'utility_predictor', 'z_projection', 'utility_projection', 'hypernets', 'query_projection',
        'attention', 'norm', 'ff', 'teacher_fusion'} for key in missing)
    if enc.direct:
        student.model.load_state_dict(teacher.model.state_dict(), strict=True)
    else:
        enc.teacher_fusion.load_state_dict(teacher.obs_encoder.fusion.state_dict())
        assert not torch.equal(student.model.final_conv[-1].weight, teacher.model.final_conv[-1].weight)
    student.set_normalizer(teacher.normalizer)
    workspace.ema_model.load_state_dict(student.state_dict(), strict=True)
    with torch.no_grad():
        obs = teacher.normalizer.normalize(batch['obs'])
        tcond = teacher.obs_encoder(obs)
        cond = enc(obs)
        assert cond.shape == tcond.shape and torch.isfinite(cond).all()
        if enc.direct:
            torch.testing.assert_close(cond, tcond, rtol=0, atol=0)
            t = torch.tensor([17])
            noisy = torch.zeros_like(batch['action'])
            torch.testing.assert_close(student.model(noisy, t, global_cond=cond),
                                       teacher.model(noisy, t, global_cond=tcond), rtol=0, atol=0)
    student.configure_epoch(0, 1)
    assert not any(p.requires_grad for p in student.model.parameters())
    student.losses(batch, torch.zeros(1, dtype=torch.long)).mean().backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in enc.fusion.parameters())
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in enc.utility_predictor.parameters())
    if not enc.direct:
        assert enc.attention.in_proj_weight.grad.abs().max() > 0
    workspace.optimizer.zero_grad(set_to_none=True)
    student.configure_epoch(1, 1)
    atomic_json(Path(workspace.output_dir) / 'preflight.json', dict(
        condition_dim=cond.shape[1], inherited_unet=enc.direct, warmup_gradients_checked=True,
        exact_native_condition_and_epsilon=enc.direct))


def main(root, mode):
    teacher, tcfg = load_teacher(root)
    cfg = configure(root, mode, tcfg)
    out = root / mode
    norm = out / 'normalizer.pt'
    torch.save(teacher.normalizer.state_dict(), norm.with_suffix('.tmp'))
    norm.with_suffix('.tmp').replace(norm)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    assert len(dataset) == 4356 and len(dataset.get_validation_dataset()) == 120
    latest = out / 'checkpoints/latest.ckpt'
    if latest.is_file():
        cfg.resume = str(latest)
    workspace = USBUVIPWorkspace(cfg)
    if not cfg.resume:
        batch = torch.utils.data.default_collate([dataset[0]])
        initialize(workspace, teacher, batch)
    del teacher
    gc.collect()
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda num, _: workspace.request_stop(signal.Signals(num).name))
    dataset.load_to_ram(workers=3)
    workspace.run(dataset)
    # Slurm may deliver the signal to the training step alone.
    stop_file = os.environ.get('ADAVIP_STOP_FILE')
    if stop_file and workspace.stop_reason in ('SIGTERM', 'SIGUSR1'):
        Path(stop_file).touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('attention_fresh', 'direct_teacher'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.root, args.mode)
