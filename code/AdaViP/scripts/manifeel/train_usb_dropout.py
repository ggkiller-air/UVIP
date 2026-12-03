"""Train the USB upstream-DP two-input/all-input dropout experiment."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import signal
from pathlib import Path

import dill
import hydra
import torch
from omegaconf import OmegaConf

from adavip.manifeel.usb_dropout import USBDropoutWorkspace
from scripts.manifeel.train_single_task_teacher import make_config as teacher_config


RATES = (0., .05, .10, .20)
LAYOUTS = {
    "paper": ("wrist", "right_tactile_camera_taxim"),
    "all": ("front", "side", "wrist", "wrist_2", "left_tactile_camera_taxim", "right_tactile_camera_taxim"),
}
LEFT_TAC = "left_tactile_camera_taxim"
RIGHT_TAC = "right_tactile_camera_taxim"
BALL_LAYOUTS = {
    "inputs_A": ("front", LEFT_TAC, RIGHT_TAC),
    "inputs_B": ("front", "wrist", RIGHT_TAC),
    "inputs_C": ("front", LEFT_TAC),
    "inputs_D": ("front", "side", RIGHT_TAC),
    "inputs_E": ("front", "side", "wrist", LEFT_TAC, RIGHT_TAC),
}


def make_config(layout: str, dropout: float, output: Path, archive: Path | None = None,
                *, task_id: str = "usb_insertion", checkpoint_every_epochs: int = 100, stop_after_epochs: int = 0):
    if layout not in LAYOUTS and not (task_id == "ball_sorting" and layout in BALL_LAYOUTS):
        raise ValueError(f"Unknown {task_id} input layout: {layout}")
    if dropout not in RATES:
        raise ValueError(f"Unsupported dropout probability: {dropout}")
    if checkpoint_every_epochs < 1 or not 0 <= stop_after_epochs <= 1000:
        raise ValueError("Require positive checkpoint interval and stop_after_epochs in [0, 1000]")
    if layout == "all" and task_id != "usb_insertion":
        raise ValueError("All-input layout is defined for USB only")
    cfg = teacher_config(task_id, "two", False, output)
    cfg.name = f"usb_{layout}_drop{round(dropout * 100):02d}_batch8_ep1000_seed42"
    if task_id != "usb_insertion":
        cfg.name = f"{task_id}_{layout}_drop{round(dropout * 100):02d}_batch8_ep1000_seed42"
    cfg._target_ = "adavip.manifeel.usb_dropout.USBDropoutWorkspace"
    if layout == "all" or layout in BALL_LAYOUTS:
        keys = LAYOUTS["all"] if layout == "all" else BALL_LAYOUTS[layout]
        cfg.shape_meta.obs = {**{key: {"shape": [3, 256, 256], "type": "rgb"} for key in keys},
                              "state": {"shape": [7], "type": "low_dim"}}
    cfg.task.dataset.shape_meta = "${shape_meta}"
    cfg.task.dataset._target_ = "adavip.manifeel.usb_dropout.USBUpstreamDataset"
    cfg.task.env_runner.shape_meta = "${shape_meta}"
    original = OmegaConf.load(Path(__file__).resolve().parents[2] /
                             "third_party/manifeel/manifeel/config/train_diffusion_workspace.yaml")
    cfg.obs_as_global_cond = True
    cfg.n_latency_steps = 0
    cfg.policy = original.policy
    cfg.policy.n_action_steps = cfg.n_action_steps + cfg.n_latency_steps
    cfg.policy._target_ = "adavip.manifeel.usb_dropout.USBDropoutPolicy"
    cfg.policy.obs_encoder._target_ = "adavip.manifeel.usb_dropout.USBDropoutEncoder"
    cfg.policy.dropout_probability = dropout
    cfg.training.num_epochs = 1000
    cfg.runtime.checkpoint_every_epochs = checkpoint_every_epochs
    cfg.runtime.stop_after_epochs = stop_after_epochs
    cfg.runtime.checkpoint_every_steps = 0
    cfg.runtime.checkpoint_first_step = False
    cfg.runtime.validate_every = 0
    cfg.runtime.archive_dir = str(archive.resolve()) if archive else None
    OmegaConf.resolve(cfg)
    return cfg


def source_digest() -> str:
    return hashlib.sha256(Path("source.sha256").read_bytes()).hexdigest()


def verify_restore(path: Path, batch: dict) -> dict:
    payload = torch.load(path, map_location="cpu", pickle_module=dill)
    policy = hydra.utils.instantiate(payload["cfg"].policy)
    policy.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    policy.eval()
    policy.num_inference_steps = 2
    with torch.no_grad():
        action = policy.predict_action({key: value[:1] for key, value in batch["obs"].items()})["action"]
    if action.shape != (1, 8, 6) or not torch.isfinite(action).all():
        raise RuntimeError("Portable EMA action smoke failed")
    return {"strict_ema_restore": True, "action_shape": list(action.shape),
            "normalizer_fields": list(policy.normalizer.params_dict), "checkpoint_bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--dropout", type=float, choices=RATES, default=0.)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-gate", type=Path)
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--checkpoint-every-epochs", type=int, default=100)
    parser.add_argument("--stop-after-epochs", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = make_config(args.layout, args.dropout, args.output, args.archive,
                      checkpoint_every_epochs=args.checkpoint_every_epochs,
                      stop_after_epochs=args.stop_after_epochs)
    if args.config_only:
        OmegaConf.save(cfg, args.output / "config.yaml")
        return
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This run requires its own allocated H200")
    if not args.smoke:
        if args.smoke_gate is None:
            raise ValueError("Formal training needs the same-source GPU preflight")
        gate = json.loads((args.smoke_gate / "SMOKE_PASS.json").read_text())
        assert gate["layout"] == args.layout and gate["source_sha256"] == source_digest()
        assert gate["passed"] and gate["dropout_rates"] == list(RATES)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    sample = torch.utils.data.default_collate([dataset[index] for index in range(8)])
    print(json.dumps({"event": "inputs_checked", "layout": args.layout,
        "train_windows": len(dataset), "train_episodes": len(dataset.manifest["train_episodes"]),
        "observation_shapes": {key: list(value.shape) for key, value in sample["obs"].items()},
        "action_shape": list(sample["action"].shape)}), flush=True)
    dataset.load_to_ram(workers=3)
    workspace = None

    def stop(signum, frame):
        if workspace is not None:
            workspace.request_stop(signal.Signals(signum).name)

    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    if args.smoke:
        evidence = []
        hashes = set()
        for rate in RATES:
            output = args.output / f"drop{round(rate * 100):02d}"
            smoke_cfg = make_config(args.layout, rate, output)
            workspace = USBDropoutWorkspace(smoke_cfg)
            workspace.run(dataset, stop_after_steps=40)
            if workspace.stop_reason:
                raise RuntimeError("Preflight was interrupted")
            workspace = None
            gc.collect()
            torch.cuda.empty_cache()
            restored = verify_restore(output / "checkpoints/latest.ckpt", sample)
            records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            startup = next(r for r in records if r["event"] == "startup")
            hashes.add(startup["initial_state_sha256"])
            windows = [r for r in records if r["event"] == "train_step" and r["global_step"] > 1]
            assert windows and all(r["samples_per_second"] > 0 for r in windows)
            assert len(startup["trainer_cpus"]) >= int(os.environ["SLURM_CPUS_PER_TASK"])
            assert not any(r["event"] == "validation" for r in records)
            evidence.append({"dropout": rate, "startup": startup, "throughput": windows, **restored})
            gc.collect()
        workers = [json.loads(line) for line in Path(os.environ["TEACHER_AFFINITY_LOG"]).read_text().splitlines()]
        assert workers and all(r["cpus"] == startup["trainer_cpus"] for r in workers)
        assert len(hashes) == 1, "Dropout rates changed model initialization"
        report = {"passed": True, "layout": args.layout, "source_sha256": source_digest(),
                  "dropout_rates": list(RATES), "steps_per_rate": 40, "evidence": evidence,
                  "worker_affinities": workers}
        (args.output / "SMOKE_PASS.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    latest = args.output / "checkpoints/latest.ckpt"
    if latest.exists():
        cfg.resume = str(latest)
    workspace = USBDropoutWorkspace(cfg)
    workspace.run(dataset)


if __name__ == "__main__":
    main()
