"""Train a validated L1 input-dropout protocol on one allocated H200."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
from pathlib import Path

import torch
from omegaconf import OmegaConf

from adavip.manifeel.l1_dropout import L1DropoutWorkspace
from adavip.manifeel.full_sensor_schema import IMAGE_KEYS
from torch.utils.data import default_collate
from diffusion_policy.common.pytorch_util import dict_apply
from scripts.manifeel.language_runtime import configure_profile
from scripts.manifeel.l1_training_protocol import validate_l1_training_protocol


def preflight(workspace: L1DropoutWorkspace) -> None:
    """Check the configured real batch and all masks without optimizer or RNG updates."""
    with torch.random.fork_rng(devices=[0]):
        batch_size = int(workspace.cfg.dataloader.batch_size)
        dataset = workspace._make_dataset()
        policy = workspace.model
        # Loading this normalizer rebuilds its ParameterDict on CPU.
        policy.set_normalizer(dataset.get_normalizer())
        policy.to("cuda:0")
        if any(parameter.device != policy.device for parameter in policy.normalizer.parameters()):
            raise RuntimeError("Preflight normalizer must share the policy device")
        batch = dict_apply(default_collate([dataset[index] for index in range(batch_size)]),
                           lambda tensor: tensor.to("cuda:0"))
        encoder = policy.obs_encoder
        observations = policy.normalizer.normalize(batch["obs"])
        if any(value.device != policy.device for value in observations.values()):
            raise RuntimeError("Preflight normalized observations must stay on the policy device")
        with torch.no_grad():
            tokens = encoder.encode_sensor_tokens(observations)
            language = encoder.language_embedding(observations)
            expected = encoder.condition_state(encoder.fuse_state_tokens(tokens), language)
            actual = encoder.condition_state(encoder.fuse_state_tokens(
                tokens, torch.ones(batch_size, 6, dtype=torch.bool, device=policy.device)), language)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        ids = torch.arange(batch_size, device=policy.device) % 10
        sample = policy.prepare_denoising_sample(batch, generator=torch.Generator(device=policy.device).manual_seed(700042))
        losses = policy.compute_loss_per_sample(batch, ids, sample)
        losses.mean().backward()
        gradient_norms = {key: float(next(encoder.image_encoders[key].parameters()).grad.norm())
                          for key in IMAGE_KEYS}
        if not torch.isfinite(losses).all() or not all(value > 0 for value in gradient_norms.values()):
            raise RuntimeError("L1 dropout real-data preflight failed")
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), workspace.cfg.training.gradient_clip_norm,
                                             error_if_nonfinite=True)
        policy.zero_grad(set_to_none=True)
        report = {"passed": True, "batch_size": batch_size, "all_ten_conditions": True,
                  "full_input_exact_parity": True, "action_loss": float(losses.mean()),
                  "gradient_norm": float(norm), "image_gradient_norms": gradient_norms,
                  "optimizer_updates": 0, "source_fingerprint": workspace._source_fingerprint(),
                  "normalizer_device": str(next(policy.normalizer.parameters()).device),
                  "normalized_observation_device": str(observations["state"].device),
                  "trainer_affinity": sorted(os.sched_getaffinity(0))}
        (Path(workspace.output_dir) / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "preflight_passed", **report}), flush=True)


def main() -> None:
    """Enforce the original L1 protocol and save exact state on scheduler signals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-gate", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    OmegaConf.resolve(cfg)
    validate_l1_training_protocol(cfg)
    dense_dropout = cfg.get("protocol_variant") in ("l1_dropout05_e1000", "l1_dropout05_e1000_stop100")
    if args.preflight_only and not dense_dropout:
        raise ValueError("The bounded preflight is for the dense 5% dropout protocol")
    if dense_dropout:
        source_sha256 = hashlib.sha256(Path("source.sha256").read_bytes()).hexdigest()
        if not args.preflight_only:
            if args.smoke_gate is None:
                raise ValueError("Dense dropout training requires its same-source GPU preflight")
            gate = json.loads((args.smoke_gate / "SMOKE_PASS.json").read_text())
            if not (gate["passed"] and gate["source_sha256"] == source_sha256
                    and gate["batch_size"] == 64 and gate["num_epochs"] == 1000
                    and gate["full_input_probability"] == .95
                    and gate.get("stop_after_epochs", 0) == cfg.runtime.get("stop_after_epochs", 0)
                    and gate["checkpoint_epochs"] == list(cfg.training.checkpoint_epochs)):
                raise ValueError("GPU preflight source or training configuration differs")
        else:
            if cfg.resume:
                raise ValueError("Preflight must start from fresh initialization")
            cfg.runtime.stop_after_steps = 40
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "H200" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Training requires exactly one allocated H200")
    profile = os.environ.get("LC_RUNTIME_PROFILE", "stage0")
    if profile != "stage0":
        raise ValueError("Restored L1 training requires the original final stage0 runtime")
    runtime = {"profile": profile, **configure_profile(profile),
               "job_id": os.environ.get("SLURM_JOB_ID"),
               "trainer_affinity": sorted(os.sched_getaffinity(0)),
               "allocated_cpus": os.environ.get("SLURM_CPUS_PER_TASK")}
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"runtime_{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(
        json.dumps(runtime, indent=2) + "\n")
    print(json.dumps({"event": "l1_dropout_runtime", **runtime}), flush=True)
    workspace = L1DropoutWorkspace(cfg, cfg.output_dir)

    def request_stop(signum: int, frame: object) -> None:
        workspace.request_stop(signal.Signals(signum).name)

    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    if args.preflight_only:
        preflight(workspace)
    workspace.run()
    if args.preflight_only:
        if workspace.global_step != 40 or workspace._stop_requested != "bounded_cpu_test":
            if workspace._stop_requested:
                (output / "RETRY_PREFLIGHT").write_text(str(workspace._stop_requested) + "\n")
            raise RuntimeError("GPU preflight did not finish its 40 optimizer updates")
        trainer_cpus = sorted(os.sched_getaffinity(0))
        workers = workspace._persistent_loader._iterator._workers
        affinities = [{"pid": worker.pid, "cpus": sorted(os.sched_getaffinity(worker.pid))}
                      for worker in workers]
        if len(trainer_cpus) < int(os.environ["SLURM_CPUS_PER_TASK"]) or len(affinities) != 8:
            raise RuntimeError("GPU preflight CPU/worker allocation differs")
        if not all(len(worker["cpus"]) == 1 and set(worker["cpus"]) <= set(trainer_cpus)
                   for worker in affinities):
            raise RuntimeError("GPU preflight worker affinity differs")
        report = {"passed": True, "source_sha256": source_sha256,
                  "batch_size": cfg.dataloader.batch_size, "num_epochs": cfg.training.num_epochs,
                  "full_input_probability": cfg.policy.full_input_probability,
                  "stop_after_epochs": cfg.runtime.get("stop_after_epochs", 0),
                  "checkpoint_epochs": list(cfg.training.checkpoint_epochs),
                  "optimizer_updates": workspace.global_step, "ema_updates": workspace.ema_step,
                  "trainer_cpus": trainer_cpus, "workers": affinities,
                  "checkpoint_bytes": (output / "checkpoints/latest.ckpt").stat().st_size,
                  "runtime": runtime}
        (output / "SMOKE_PASS.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "smoke_passed", **report}), flush=True)


if __name__ == "__main__":
    main()
