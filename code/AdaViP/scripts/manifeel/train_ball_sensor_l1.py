"""Train or resume the language-free Ball Sorting L1 comparison."""
import gc
from pathlib import Path
import signal
import sys

import hydra
from omegaconf import OmegaConf
import torch
from torch.utils.data import default_collate

from scripts.manifeel.language_runtime import configure_profile
from scripts.manifeel.train_single_task_teacher import verify_checkpoint
from adavip.manifeel.utility_label_store import atomic_json


def main(config_path):
    """Check the first 40 updates and EMA restore, then continue the same run."""
    cfg = OmegaConf.load(config_path)
    out = Path(cfg.output_dir)
    latest = out / "checkpoints/latest.ckpt"
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError("One allocated H200 required")
    configure_profile("stage0")
    torch.set_num_threads(4)
    if not (out / "preflight.json").exists():
        if not latest.exists():
            cfg.runtime.stop_after_steps = 40
            workspace = hydra.utils.get_class(cfg._target_)(cfg, str(out))
            workspace.run()
            if workspace.global_step != 40:
                return
            del workspace
            gc.collect()
            torch.cuda.empty_cache()
        sample_cfg = cfg.dataset.copy()
        sample_cfg._target_ = "adavip.manifeel.language_conditioning_dataset.LanguageConditioningDataset"
        sample = default_collate([hydra.utils.instantiate(sample_cfg)[0]])
        evidence = verify_checkpoint(latest, sample)
        assert set(evidence["normalizer_fields"]) == set(cfg.shape_meta.obs) | {"action"}
        atomic_json(out / "preflight.json", evidence)
    cfg.runtime.stop_after_steps = 0
    cfg.resume = str(latest)
    workspace = hydra.utils.get_class(cfg._target_)(cfg, str(out))
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda signum, _: workspace.request_stop(signal.Signals(signum).name))
    workspace.run()


if __name__ == "__main__":
    main(sys.argv[1])
