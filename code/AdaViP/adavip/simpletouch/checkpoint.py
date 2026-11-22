"""Load an immutable Stage2 raw/EMA adapter on its exact released teacher."""

from pathlib import Path
import torch

from . import runtime as rt
from .run import attach, load_teacher


def load_student(checkpoint, *, ema=True):
    """Return a policy implementing native sample_actions, with strict provenance."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    root = Path(config["teacher"])
    for path, expected in (
        (root/"actor/model_state_dict/full_weights.pt", saved["teacher_sha256"]),
        (root/"norm_stats.json", config["norm_sha256"]),
        (Path(config["tokenizer"]), config["tokenizer_sha256"]),
    ):
        if rt.digest(path) != expected:
            raise ValueError(f"Checkpoint dependency hash mismatch: {path}")
    model = attach(load_teacher(config), config)
    rt.restore_parameters(model, saved, use_ema=ema)
    model.requires_grad_(False).eval()
    return model, config
