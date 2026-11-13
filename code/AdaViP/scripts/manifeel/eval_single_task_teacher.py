#!/usr/bin/env python3
"""Evaluate a saved single-task teacher EMA with complete sensor observations."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random

import isaacgym  # noqa: F401 -- must precede torch
import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from adavip.manifeel.device_runner import DeviceAwareManifeelRunner
from adavip.manifeel.paired_evaluation import PairedRolloutRecorder


class SeededTeacher:
    """Keep diffusion RNG independent from simulator initialization and resets."""

    def __init__(self, policy: torch.nn.Module, seed: int) -> None:
        self.policy = policy
        self.device, self.dtype = policy.device, policy.dtype
        self.state = torch.Generator(device=self.device).manual_seed(seed).get_state()

    def reset(self) -> None:
        """Preserve the policy's standard stateless rollout reset."""
        self.policy.reset()

    def predict_action(self, obs_dict: dict) -> dict:
        """Advance only this policy's CUDA diffusion RNG stream."""
        with torch.random.fork_rng(devices=[self.device]):
            torch.cuda.set_rng_state(self.state, self.device)
            result = self.policy.predict_action(obs_dict)
            self.state = torch.cuda.get_rng_state(self.device)
        return result


def main() -> None:
    """Strictly restore EMA and normalizer, then persist official rollout metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--n-test", default=10, type=int)
    parser.add_argument("--max-steps", default=500, type=int)
    parser.add_argument("--test-start-seed", default=100000, type=int)
    parser.add_argument("--policy-seed", default=42, type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(args.checkpoint, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    assert cfg.policy._target_ == "adavip.manifeel.single_task_teacher.SingleTaskTeacherPolicy"
    task, sensors, dropout, *_ = args.run_name.split("_")
    expected_task = {"plug": "power_plug_insertion", "usb": "usb_insertion", "sorting": "ball_sorting"}[task]
    assert cfg.task.name == expected_task
    assert cfg.dataloader.batch_size == cfg.val_dataloader.batch_size == 8
    assert cfg.training.num_epochs == 400 and cfg.training.seed == 42
    assert cfg.n_obs_steps == 2 and cfg.horizon == 16 and cfg.n_action_steps == 8
    assert cfg.policy.num_inference_steps == 100 and cfg.training.use_ema
    assert cfg.policy.full_input_probability == (0.6 if dropout == "drop40" else 1.0)
    image_keys = [key for key, item in cfg.shape_meta.obs.items() if item.type == "rgb"]
    assert len(image_keys) == (5 if sensors == "five" else 2)
    if sensors == "two":
        assert image_keys == ["front" if task == "sorting" else "wrist", "right_tactile_camera_taxim"]
    metadata = {key: dill.loads(payload["pickles"][key]) for key in ("epoch", "global_step")}
    if args.checkpoint.stem.startswith("epoch"):
        assert metadata["epoch"] == int(args.checkpoint.stem[5:])
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    assert set(policy.normalizer.params_dict) == set(cfg.shape_meta.obs) | {"action"}
    assert all(torch.isfinite(value).all() for value in policy.state_dict().values())
    metadata.update(weights="ema", strict_restore=True, image_keys=image_keys,
                    full_input_probability=float(cfg.policy.full_input_probability))
    OmegaConf.save(cfg, args.output_dir / "checkpoint_config.yaml")
    del payload
    gc.collect()
    torch.cuda.set_device(args.device)
    policy.to(args.device).eval().requires_grad_(False)
    conditioned = SeededTeacher(policy, args.policy_seed)
    random.seed(args.test_start_seed)
    np.random.seed(args.test_start_seed)
    torch.manual_seed(args.test_start_seed)
    torch.cuda.manual_seed_all(args.test_start_seed)
    config_root = Path(__file__).resolve().parents[2] / "third_party/manifeel/manifeel/config"
    os.environ["MANIFEEL_DEVICE"] = args.device
    with hydra.initialize_config_dir(config_dir=str(config_root), version_base=None):
        runner = DeviceAwareManifeelRunner(
            output_dir=str(args.output_dir), shape_meta=OmegaConf.to_container(cfg.shape_meta, resolve=True),
            isaacgym_cfg_name=cfg.task.isaacgym_cfg_name, device=args.device,
            n_test=args.n_test, n_test_vis=0, max_steps=args.max_steps,
            test_start_seed=args.test_start_seed, n_obs_steps=2, n_action_steps=8,
            tactile_size=[256, 256],
        )
        recorder = PairedRolloutRecorder(runner.env.env.env, args.output_dir)
        runner.env.env.env = recorder
        OmegaConf.save(recorder.env.cfg, args.output_dir / "simulator_config.yaml")
        try:
            with torch.no_grad():
                results = runner.run(conditioned)
            metrics = recorder.save(results)
        finally:
            runner.env.close()
    score = float(results["test/mean_score"])
    assert np.isfinite(score) and 0 <= score <= 1
    assert metrics["metric_disagreements"] == 0 and not metrics["any_timeout"]
    report = dict(checkpoint=str(args.checkpoint.resolve()), run_name=args.run_name,
                  task_id=expected_task, checkpoint_metadata=metadata,
                  n_test=args.n_test, max_steps=args.max_steps,
                  test_start_seed=args.test_start_seed, policy_seed=args.policy_seed,
                  protocol="full-input EMA; independent diffusion RNG; official maximum reward mean")
    report["test/mean_score"] = score
    (args.output_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
