#!/usr/bin/env python3
"""Replay captured raw L1 observations with matched diffusion noise, no simulator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from adavip.manifeel.full_sensor_evaluation import load_evaluation_policy
from adavip.manifeel.l1_counterfactual import CounterfactualProbe, MODES, per_example_metrics, region_donor_indices
from adavip.manifeel.task_protocol import DEFAULT_TASK_SPECS


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--captures-dir", required=True, type=Path)
    parser.add_argument("--capture-pattern", default="*.pt")
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--task-id", required=True, choices=[spec.task_id for spec in DEFAULT_TASK_SPECS])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-captures", type=int, default=12)
    parser.add_argument("--noise-seeds", nargs="+", type=int, default=[13, 29])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--verify-native", action="store_true")
    parser.add_argument("--require-native-exact", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_captures < 1:
        parser.error("Positive batch-size and max-captures required")
    if args.require_native_exact and not args.verify_native:
        parser.error("--require-native-exact requires --verify-native")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    policy, cfg, metadata = load_evaluation_policy(args.checkpoint, args.device, "ema")
    if policy.num_inference_steps != 100:
        raise ValueError("Formal replay requires the native DDPM100 inference setting")
    action_dim = next(spec.action_dim for spec in DEFAULT_TASK_SPECS if spec.task_id == args.task_id)
    captures = sorted(args.captures_dir.glob(args.capture_pattern))[:args.max_captures]
    if not captures:
        raise ValueError("No captures found")
    modes = ["full", "full_repeat"] + [mode for mode in args.modes if mode != "full"]
    protocol = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_metadata=metadata,
                    task_id=args.task_id, action_dim=action_dim, device=args.device,
                    batch_size=args.batch_size, noise_seeds=args.noise_seeds, modes=modes,
                    calibration=str(args.calibration.resolve()), capture_paths=[str(p) for p in captures],
                    observation_contract="raw pre-normalizer policy observations, fixed within each comparison",
                    interpretation="Same-state policy sensitivity; new seeds do not reconstruct original rollout actions; physical units are commanded deltas, not realized movement",
                    donor_rule="within each complete capture, cycle pre-success environments separately in near/far geometric regions; singleton and post-success rows retain own utility; eligible counts reported; raw predicted utility computed with fixed replay minibatches",
                    aggregation="per observation/noise comparisons; frames and noise repeats are not independent episodes",
                    control="native full followed by full_repeat with identical explicit generator seed and batch layout")
    atomic_json(args.output_dir / "protocol.json", protocol)
    rows, audits = [], []
    observation_count = 0
    started = time.time()
    with CounterfactualProbe(policy, args.calibration) as probe:
        for capture_index, path in enumerate(captures):
            payload = torch.load(path, map_location="cpu")
            if "observations" not in payload:
                raise ValueError(f"Capture lacks observations: {path}")
            observations = payload["observations"]
            total = next(iter(observations.values())).shape[0]
            observation_count += total
            if any(value.shape[0] != total for value in observations.values()):
                raise ValueError("Capture batch dimensions disagree")
            environment_indices = list(payload.get("environment_indices", range(total)))
            if len(environment_indices) != total:
                raise ValueError("Environment index count mismatch")
            geometry = payload.get("geometry", {})
            if not all(key in geometry for key in ("near", "ever_success", "distance_m")):
                raise ValueError("Capture needs near/ever_success/distance_m geometry for region-aware replay")
            near = np.asarray(geometry["near"], dtype=bool)
            ever_success = np.asarray(geometry["ever_success"], dtype=bool)
            distances = np.asarray(geometry["distance_m"])
            donor_indices, swap_eligible = region_donor_indices(near, ever_success)
            capture_output = args.output_dir / f"capture{capture_index:03d}"
            capture_output.mkdir()
            capture_audit = dict(source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 decision=int(payload["decision"]), control_step=int(payload["control_step"]),
                                 environment_indices=environment_indices, captured_batch=total,
                                 replay_batch=args.batch_size, original_device=str(payload.get("device", "unknown")))
            if args.verify_native:
                required = ("generator_state", "original_action", "original_action_pred")
                if not all(key in payload for key in required):
                    raise ValueError(f"Native verification needs {required}")
                if total > args.batch_size:
                    raise ValueError("Native action verification requires full original batch")
                batch = {k: v.to(device=policy.device, dtype=policy.dtype) for k, v in observations.items()}
                native = probe.run(batch, "full", generator_state=payload["generator_state"])
                errors = {}
                for key in ("action", "action_pred"):
                    expected = payload[f"original_{key}"].to(native[key])
                    errors[key] = dict(bitwise_equal=bool(torch.equal(native[key], expected)),
                                       max_abs_error=float((native[key] - expected).abs().max()))
                capture_audit["native_reconstruction"] = errors
                if args.require_native_exact and not all(v["bitwise_equal"] for v in errors.values()):
                    raise ValueError(f"Captured action reconstruction mismatch: {errors}")
                del native, batch
            # Use fixed, full-capture donor mapping; never compute roll/shuffle separately per minibatch.
            utilities = []
            probe.mode = "full"
            with torch.no_grad():
                for start in range(0, total, args.batch_size):
                    batch = {k: v[start:start + args.batch_size].to(device=policy.device, dtype=policy.dtype)
                             for k, v in observations.items()}
                    utilities.append(probe.encode(batch)["u_hat"].detach())
            utility_all = torch.cat(utilities)
            donors = utility_all[torch.as_tensor(donor_indices, device=policy.device)]
            capture_audit["donor_environment_indices"] = [environment_indices[i] for i in donor_indices]
            capture_audit["swap_eligible_environments"] = int(swap_eligible.sum())
            capture_audit["pre_success_environments"] = int((~ever_success).sum())
            for noise_seed in args.noise_seeds:
                chunks = {mode: {} for mode in modes}
                for start in range(0, total, args.batch_size):
                    stop = min(total, start + args.batch_size)
                    batch = {k: v[start:stop].to(device=policy.device, dtype=policy.dtype)
                             for k, v in observations.items()}
                    # Fixed derivation prevents different minibatches sharing the same noise.
                    paired_seed = int(noise_seed) + start * 1000003
                    baseline = probe.run(batch, "full", noise_seed=paired_seed)
                    for mode in modes:
                        donor = donors[start:stop] if mode == "utility_swap" else None
                        value = baseline if mode == "full" else probe.run(batch, mode, noise_seed=paired_seed, donor=donor)
                        audit = probe.audit(baseline, value, mode, donor)
                        metrics = per_example_metrics(baseline, value, action_dim)
                        for index in range(stop - start):
                            row = dict(capture=str(path), decision=int(payload["decision"]),
                                       control_step=int(payload["control_step"]), environment_index=environment_indices[start + index],
                                       noise_seed=int(noise_seed), paired_seed=paired_seed, mode=mode,
                                       near=bool(near[start + index]), pre_success=bool(not ever_success[start + index]),
                                       distance_m=float(distances[start + index]),
                                       utility_swap_eligible=bool(swap_eligible[start + index]),
                                       donor_environment_index=environment_indices[donor_indices[start + index]])
                            row.update({key: float(tensor[index]) for key, tensor in metrics.items()})
                            rows.append(row)
                        for key, tensor in value.items():
                            chunks[mode].setdefault(key, []).append(tensor.detach().cpu().numpy())
                        if mode == "full_repeat":
                            audits.append(dict(capture=str(path), noise_seed=int(noise_seed), batch_start=start, **audit))
                    del baseline, value, batch
                arrays = {f"{mode}__{key}": np.concatenate(values, axis=0)
                          for mode, fields in chunks.items() for key, values in fields.items()}
                np.savez_compressed(capture_output / f"noise{noise_seed}.npz", **arrays)
            atomic_json(capture_output / "audit.json", capture_audit)
            atomic_json(args.output_dir / "status.json", dict(state="running", completed_captures=capture_index + 1,
                        total_captures=len(captures), elapsed_seconds=time.time() - started))
            print(f"Completed {path.name}: {capture_index + 1}/{len(captures)}", flush=True)
    with (args.output_dir / "per_observation_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in modes:
        selected = [row for row in rows if row["mode"] == mode and row["pre_success"]
                    and (mode != "utility_swap" or row["utility_swap_eligible"])]
        summary[mode] = dict(observation_noise_rows=len(selected), means={
            key: float(np.mean([row[key] for row in selected])) if selected else None
            for key in rows[0] if key.endswith(("_rms", "_norm", "_cosine", "mean_head"))})
    atomic_json(args.output_dir / "summary.json", dict(task_id=args.task_id, captures=len(captures),
                observations=observation_count,
                descriptive_observation_noise_means=summary, note="Pre-success rows only; utility_swap further requires eligible donors. These means are not independent-sample estimates; aggregate by original rollout environment for inference."))
    atomic_json(args.output_dir / "repeat_audits.json", audits)
    result = dict(state="complete", captures=len(captures), rows=len(rows),
                  full_repeat_checks=len(audits), all_repeat_checks_passed=True, elapsed_seconds=time.time() - started)
    atomic_json(args.output_dir / "status.json", result)
    atomic_json(args.output_dir / "COMPLETE.json", result)


if __name__ == "__main__":
    main()
