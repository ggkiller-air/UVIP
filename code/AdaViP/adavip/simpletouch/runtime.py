"""Persistent provenance, atomic resumable checkpoints and paired scoring."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

STOP = False


def stopping():
    path = os.environ.get("UVIP_STOP_FILE")
    return STOP or bool(path and Path(path).exists())


def install_signals():
    def request_stop(*_):
        global STOP
        STOP = True
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True)+"\n")
    os.replace(pending, path)


def event(output, kind, **values):
    record = dict(event=kind, time=time.time(), **values)
    line = json.dumps(record, sort_keys=True)
    with (Path(output)/"events.jsonl").open("a") as handle:
        handle.write(line+"\n")
    print(line, flush=True)


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(directory, payload, permanent=None):
    """Replace latest atomically; immutable periodic snapshots are never pruned."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pending, latest = directory/"latest.tmp", directory/"latest.pt"
    with pending.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, latest)
    if permanent:
        target = directory/permanent
        if target.exists():
            raise FileExistsError(f"Refusing to replace permanent checkpoint {target}")
        os.link(latest, target)


def restore_parameters(model, payload, use_ema=False):
    params = dict(model.named_parameters())
    expected = {name for name in params if name.startswith("uvip.") or ".lora_a" in name or ".lora_b" in name}
    saved = payload["ema" if use_ema else "parameters"]
    if set(saved) != expected:
        raise ValueError("Adapter parameter names differ from checkpoint")
    with torch.no_grad():
        for name, value in saved.items():
            if value.shape != params[name].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint parameter {name}")
            params[name].copy_(value)


def paired_noise(ids, draw, seed, device):
    values = [np.random.default_rng(np.random.SeedSequence([seed, int(i), draw])).standard_normal(
        (50, 32), dtype=np.float32) for i in ids]
    return torch.as_tensor(np.stack(values), device=device)


def learning_rates(action_step, total, warmup=False):
    if warmup:
        return dict(predictor=1e-4, uvip=0., action_lora=0.)
    scale = min((action_step+1)/500., 1.)
    progress = max(0, action_step-500)/max(1, total-500)
    scale *= .1 + .9 * .5 * (1 + math.cos(math.pi*min(progress, 1)))
    return dict(predictor=1e-4*scale, uvip=1e-4*scale, action_lora=5e-5*scale)
