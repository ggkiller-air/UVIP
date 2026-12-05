"""Run the paired, frozen single-task A trainer with the precomputed label permutation."""
import argparse
import gc
import json
import signal
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from scripts.manifeel.train_usb_uvip import initialize
from scripts.manifeel.train_single_task_teacher import verify_checkpoint
from adavip.manifeel.utility_label_store import atomic_json


def run(task, smoke):
    cfg = OmegaConf.load(task / 'launch.yaml')
    output = task / ('preflight' if smoke else 'train')
    cfg.output_dir = str(output)
    latest = output / 'checkpoints/latest.ckpt'
    if smoke:
        cfg.runtime.archive_dir = None
        cfg.runtime.stop_after_epochs = 3
    elif latest.is_file():
        cfg.resume = str(latest)
    ds = hydra.utils.instantiate(cfg.task.dataset)
    if ds.manifest['label_contract'] != cfg.uvip.label_contract:
        raise ValueError('The label permutation differs from the paired launch')
    workspace = hydra.utils.get_class(cfg._target_)(cfg)
    if not cfg.resume:
        initialize(workspace)
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: workspace.request_stop(signal.Signals(signum).name))
    if not smoke:
        ds.load_to_ram(workers=3)
        workspace.run(ds)
        return
    ds.rows = ds.rows[:160]
    batch = torch.utils.data.default_collate([ds[0]])
    workspace.run(ds, stop_after_steps=40)
    if workspace.stop_reason:
        return
    if workspace.global_step != 40:
        raise ValueError('Expected 20 warmup and 20 joint updates')
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)
    del workspace
    gc.collect()
    torch.cuda.empty_cache()
    baseline = json.loads((task / 'baseline.json').read_text())
    events = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    startup = next(row for row in reversed(events) if row['event'] == 'startup')
    steps = {row['global_step']:row for row in events if row['event']=='train_step'}
    assert startup['initial_state_sha256'] == baseline['initial_state_sha256']
    assert startup['provenance']['normalizer_sha256'] == baseline['provenance']['normalizer_sha256']
    assert steps[20]['utility_only'] and steps[20]['action_loss'] == 0
    assert not steps[40]['utility_only'] and steps[40]['action_loss'] > 0
    restored = verify_checkpoint(latest, batch)
    atomic_json(output / 'PASS.json', {**restored, 'initial_state_sha256':startup['initial_state_sha256'],
                'paired_normalizer':True, 'warmup_steps':20, 'joint_steps':20})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected one allocated H200')
    torch.set_num_threads(4)
    gate = args.task / 'preflight/PASS.json'
    if not gate.is_file():
        run(args.task, True)
    if gate.is_file():
        run(args.task, False)
