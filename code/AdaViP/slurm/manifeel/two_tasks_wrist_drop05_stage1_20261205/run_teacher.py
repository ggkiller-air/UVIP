"""Train a wrist teacher from its resolved configuration after a portable EMA smoke."""
import argparse
import gc
import signal
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from adavip.manifeel.utility_label_store import atomic_json
from scripts.manifeel.train_single_task_teacher import verify_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task_dir', type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected one H200')
    torch.set_num_threads(4)
    for smoke in (True, False):
        cfg = OmegaConf.load(args.task_dir / 'launch.yaml')
        output = args.task_dir / ('preflight' if smoke else 'teacher')
        if smoke and (output / 'PASS.json').is_file():
            continue
        cfg.output_dir = str(output)
        latest = output / 'checkpoints/latest.ckpt'
        if smoke:
            cfg.runtime.archive_dir = None
        elif latest.is_file():
            cfg.resume = str(latest)
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        workspace = hydra.utils.get_class(cfg._target_)(cfg)
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, lambda number, frame: workspace.request_stop(signal.Signals(number).name))
        if smoke:
            sample = torch.utils.data.default_collate([dataset[0]])
            workspace.run(dataset, stop_after_steps=40)
            if workspace.stop_reason:
                return
            del workspace
            gc.collect()
            torch.cuda.empty_cache()
            atomic_json(output / 'PASS.json', verify_checkpoint(latest, sample))
        else:
            dataset.load_to_ram(workers=3)
            workspace.run(dataset)


if __name__ == '__main__':
    main()
