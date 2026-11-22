"""One task: verify original teacher, paired labels, one epoch predictor, Stage2."""

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from . import runtime as rt
from .data import EpochCursor, NativeData, presence_table
from .integration import SimpleTouchUVIP, sample_time, Pi0, native_model


def load_teacher(config):
    from scripts.univtac.serve_policy import SimpleTacPolicy
    args = argparse.Namespace(checkpoint=config["teacher"], device="cuda:0", num_steps=10,
                              task=config["task"], norm_stats=None, tokenizer=config["tokenizer"],
                              tactile_encoder=config["t3_path"], tactile_mode="auto",
                              checkpoint_verify_mode="full")
    policy = SimpleTacPolicy(args)
    cfg = policy._model._config
    if cfg.tactile_expert_wam_mode != "fast" or cfg.tactile_expert_future_loss_weight != .01:
        raise ValueError("Expected the released Fast / auxiliary-weight 0.01 policy")
    return policy._model


def attach(model, config):
    from rlinf.data.datasets.openpi_pytorch.univtac import TASK_PROMPTS
    from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_data_loader import _PaligemmaTokenizer
    model.__class__ = SimpleTouchUVIP
    model.attach_uvip(config["lora_rank"])
    model.span_tokenizer = _PaligemmaTokenizer(config["tokenizer"], 200)
    model.span_prompt = TASK_PROMPTS[config["task"]]
    return model


def backward_preflight(model, config, output):
    """Real future targets, native loss parity, adapter gradients and resume."""
    data = NativeData(config, future=True, online_future=True)
    ids = np.linspace(len(data)//4, 3*len(data)//4, config["micro_batch_size"], dtype=np.int64)
    started = time.monotonic()
    obs, actions, p_mask, l_mask = data.batch(ids)
    model._prefix_override = model._touch_override = None
    model.set_phase("warmup")
    with torch.no_grad():
        prepared = native_model._observation_to_dtype(
            native_model.preprocess_observation(obs, train=False), model.embed_dtype)
        joint_current, future = model.encode_tactile_expert_endpoints(prepared)
        online_current = model.encode_policy_tactile(prepared)
        t3_batch_difference = float((joint_current.float()-online_current.float()).abs().max())
        # Match the actual Stage2 input contract: online current T3 plus immutable
        # future targets. Encoding current+all futures together changes T3 GEMM
        # batch shapes and BF16 rounding; it is not the cached-target train path.
        obs = replace(obs, tactile_world_future_latents=future,
                      tactile_future_images=None)
        noise = rt.paired_noise(ids, 1, config["seed"], actions.device)
        times = torch.full((len(ids),), .4, device=actions.device)
        future_noise = torch.randn_like(future)
        future_times = torch.full((len(ids),), .7, device=actions.device)
        preprocess = native_model.preprocess_observation
        # Only this comparison disables upstream augmentation, matching the
        # deliberate deterministic-input UVIP training contract.
        with patch.object(native_model, "preprocess_observation", lambda o, **kw: preprocess(o, train=False)):
            expected_action, auxiliary = Pi0.compute_loss(
                model, obs, actions, train=True, noise=noise, time=times,
                tactile_future_noise=future_noise, tactile_future_time=future_times,
                return_auxiliary_losses=True)
    model.set_phase("stage2")
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    original = {n:p.detach().clone() for n,p in params.items()}
    optimizer = torch.optim.AdamW(params.values(), lr=1e-4)
    features = model.encode_observation(obs, p_mask, l_mask)
    context = model.context_cache(features)
    per_sample = model.action_loss(context, actions, noise, times)
    aloss = per_sample.mean()
    floss = model.future_loss(context, future, future_noise, future_times)
    torch.testing.assert_close(per_sample, expected_action.mean(-1), rtol=0, atol=0)
    torch.testing.assert_close(floss, auxiliary["tactile_expert_future_loss"], rtol=0, atol=0)
    uloss = (model.last_utility-1).square().mean()
    total = aloss + .01*floss + .05*uloss
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite real-data preflight gradient")
    for kind in ("uvip.film.", "uvip.utility_predictor."):
        if not any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in params.items() if n.startswith(kind)):
            raise AssertionError(f"Missing {kind} gradient")
    if not any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in params.items() if ".lora_b" in n):
        raise AssertionError("Missing action-LoRA gradient")
    optimizer.step()
    saved = dict(parameters={n:p.detach().cpu() for n,p in params.items()},
                 ema={n:p.detach().cpu() for n,p in params.items()},
                 optimizer=optimizer.state_dict(), rng=rt.rng_state())
    rt.save_checkpoint(output/"preflight_restore", saved)
    del saved
    restored = torch.load(output/"preflight_restore/latest.pt", map_location="cpu", weights_only=False)
    rt.restore_parameters(model, restored)
    optimizer.load_state_dict(restored["optimizer"])
    rt.restore_rng(restored["rng"])
    for name, value in params.items():
        torch.testing.assert_close(value.cpu(), restored["parameters"][name], rtol=0, atol=0)
    with torch.no_grad():
        for name, value in params.items():
            value.copy_(original[name])
    model.zero_grad(set_to_none=True)
    model._prefix_override = model._touch_override = None
    data.raw.close()
    return dict(action_loss=float(aloss.detach()), future_loss=float(floss.detach()),
                gradient_norm=float(norm), raw_restore_exact=True, micro_batch_size=len(ids),
                t3_joint_vs_online_max_abs=t3_batch_difference,
                seconds=time.monotonic()-started, peak_vram_bytes=torch.cuda.max_memory_allocated())


def preflight(model, data, config, output):
    """Check real native loss and full sampling before any training or scoring."""
    indices = np.array([len(data)//3])
    obs, actions, p_mask, l_mask = data.batch(indices)
    noise = rt.paired_noise(indices, 0, config["seed"], actions.device)
    times = torch.full((1,), .6, device=actions.device)
    with torch.no_grad():
        native_loss = model.compute_loss(obs, actions, train=False, noise=noise, time=times).mean(-1)
        native_sample = model.sample_actions(obs, noise=noise.clone(), num_steps=10)
    model = attach(model, config)
    features = model.encode_observation(obs, p_mask, l_mask)
    with torch.no_grad():
        model.uvip_enabled = False
        plain = model.action_loss(model.context_cache(features), actions, noise, times)
        model.uvip_enabled = True
        enabled = model.action_loss(model.context_cache(features), actions, noise, times)
        sample = model.sample_prepared(features, noise.clone())
        deployed = model.sample_actions(obs, noise=noise.clone(), num_steps=10)
    torch.testing.assert_close(plain, native_loss, rtol=0, atol=0)
    torch.testing.assert_close(enabled, native_loss, rtol=0, atol=0)
    torch.testing.assert_close(sample, native_sample, rtol=0, atol=0)
    torch.testing.assert_close(deployed, native_sample, rtol=0, atol=0)
    # Predictor warmup must leave the entire native policy unchanged.
    model.set_phase("warmup")
    optimizer = torch.optim.AdamW(model.uvip.utility_predictor.parameters(), lr=1e-4)
    before = {n: p.detach().clone() for n, p in model.uvip.named_parameters()}
    model.prepare(features)
    target = torch.ones_like(model.last_utility)
    loss = (model.last_utility-target).square().mean()
    loss.backward()
    optimizer.step()
    for name, parameter in model.uvip.named_parameters():
        if not name.startswith("utility_predictor."):
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    with torch.no_grad():
        after = model.sample_prepared(features, noise.clone())
    torch.testing.assert_close(after, native_sample, rtol=0, atol=0)
    with torch.no_grad():
        for name, parameter in model.uvip.named_parameters():
            parameter.copy_(before[name])
    model.zero_grad(set_to_none=True)
    model._prefix_override, model._touch_override = None, None
    backward = backward_preflight(model, config, output)
    result = dict(task=config["task"], native_loss=float(native_loss.item()),
                  full_sampling_max_abs=float((sample-native_sample).abs().max()),
                  predictor_only_policy_preserved=True, anchors=len(data),
                  warmup_updates=math.ceil(len(data)/config["batch_size"]),
                  cuda_name=torch.cuda.get_device_name(0), source_id=config["source_id"],
                  compile_limits=dict(recompile=torch._dynamo.config.recompile_limit,
                                      accumulated=torch._dynamo.config.accumulated_recompile_limit),
                  teacher_sha256=config["teacher_sha256"], backward=backward)
    rt.atomic_json(output/"PREFLIGHT.json", result)
    rt.event(output, "preflight_pass", **result)
    return model


def labels(model, data, config, output):
    directory = output/"labels"
    directory.mkdir(exist_ok=True)
    contract = {k: config[k] for k in ("task", "teacher_sha256", "source_id", "seed", "utility_k",
                                      "data_identity", "norm_sha256", "tokenizer_sha256")}
    contract.update(anchors=len(data), objective="native action flow MSE, all 32 dimensions; repeat tail",
                    signed="masked-full", color="RGB", future_targets=False,
                    conditions=presence_table().tolist(), k_times="stratified Beta(1.5,1)")
    identity = rt.fingerprint(contract)
    if (directory/"COMPLETE.json").exists():
        manifest = json.loads((directory/"COMPLETE.json").read_text())
        if manifest["identity"] != identity or manifest["utility_sha256"] != rt.digest(directory/"utility.npy"):
            raise ValueError("Label identity or content mismatch")
        return manifest
    if (directory/"contract.json").exists() and json.loads((directory/"contract.json").read_text()) != contract:
        raise ValueError("Cannot resume labels with changed source/teacher/data")
    rt.atomic_json(directory/"contract.json", contract)
    model.uvip_enabled = False
    table = torch.tensor(presence_table(), device="cuda")
    batch_size = config["score_batch_size"]
    started = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            ids = np.arange(start, min(start+batch_size, len(data)))
            path = directory/f"batch_{start:07d}.npz"
            if path.exists():
                with np.load(path) as shard:
                    if str(shard["identity"]) != identity or not np.array_equal(ids, shard["ids"]):
                        raise ValueError(f"Invalid shard {path}")
                continue
            obs, actions, p_mask, l_mask = data.batch(ids)
            features = model.encode_observation(obs, p_mask, l_mask)
            losses = np.zeros((len(ids), 9), dtype=np.float64)
            for condition, flags in enumerate(table):
                context = model.context_cache(features, flags[None].expand(len(ids), -1))
                for draw in range(config["utility_k"]):
                    noise = rt.paired_noise(ids, draw, config["seed"], actions.device)
                    value = .001 + .999 * ((draw+.5)/config["utility_k"])**(2/3)
                    times = torch.full((len(ids),), value, device=actions.device)
                    losses[:, condition] += model.action_loss(context, actions, noise, times).float().cpu().numpy()/config["utility_k"]
                del context
            utility = (losses[:, 1:] - losses[:, :1]).astype(np.float32)
            if not np.isfinite(losses).all():
                raise FloatingPointError("Nonfinite paired labels")
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, ids=ids, losses=losses.astype(np.float32), utility=utility, identity=identity)
            os.replace(temporary, path)
            if start == 0 or start % (batch_size*20) == 0:
                rt.event(output, "labels", done=int(ids[-1])+1, total=len(data), elapsed=time.monotonic()-started)
            if rt.stopping():
                return None
    values = np.empty((len(data), 8), dtype=np.float32)
    for start in range(0, len(data), batch_size):
        with np.load(directory/f"batch_{start:07d}.npz") as shard:
            values[shard["ids"]] = shard["utility"]
    with (directory/"utility.tmp").open("wb") as handle:
        np.save(handle, values)
    os.replace(directory/"utility.tmp", directory/"utility.npy")
    rms = np.maximum(np.sqrt((values.astype(np.float64)**2).mean(0)), 1e-4)
    manifest = dict(identity=identity, anchors=len(data), rms=rms.tolist(),
                    utility_sha256=rt.digest(directory/"utility.npy"),
                    mean=values.mean(0).tolist(), negative_fraction=(values < 0).mean(0).tolist())
    rt.atomic_json(directory/"COMPLETE.json", manifest)
    model.uvip_enabled = True
    rt.event(output, "labels_complete", **manifest)
    return manifest


def train(model, data, config, output, manifest, limit=None):
    """Exactly one non-dropping warmup epoch, then a separate action-update clock."""
    model.uvip_enabled = True
    model.set_phase("stage2")
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    def role(name):
        if name.startswith("uvip.utility_predictor."):
            return "predictor"
        return "uvip" if name.startswith("uvip.") else "action_lora"
    groups = [{"params": [p for n,p in params.items() if role(n)==r], "role": r}
              for r in ("predictor", "uvip", "action_lora")]
    optimizer = torch.optim.AdamW(groups, lr=1e-4, betas=(.9,.95), eps=1e-8, weight_decay=1e-10)
    ema = {n:p.detach().clone() for n,p in params.items()}
    values = np.load(output/"labels/utility.npy", mmap_mode="r")
    rms = torch.tensor(manifest["rms"], device="cuda", dtype=torch.float32)
    identity = rt.fingerprint(dict(config=config, labels=manifest["identity"]))
    warmup_updates = math.ceil(len(data)/config["batch_size"])
    warmup_step = action_step = 0
    cursor = EpochCursor(len(data), config["batch_size"], config["seed"])
    checkpoints = output/"checkpoints"
    if (checkpoints/"latest.pt").exists():
        saved = torch.load(checkpoints/"latest.pt", map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Stage2 resume identity mismatch")
        rt.restore_parameters(model, saved)
        optimizer.load_state_dict(saved["optimizer"])
        ema = {n:v.to("cuda") for n,v in saved["ema"].items()}
        warmup_step, action_step = saved["warmup_step"], saved["action_step"]
        cursor = EpochCursor(**saved["cursor"])
        rt.restore_rng(saved["rng"])
        del saved
    rt.atomic_json(output/"trainable_parameters.json", {n:list(p.shape) for n,p in params.items()})
    rt.atomic_json(output/"training_contract.json", dict(identity=identity, config=config,
                   warmup_updates=warmup_updates, label_identity=manifest["identity"]))

    def save(permanent=None):
        payload = dict(version=1, identity=identity, config=config,
                       teacher_sha256=config["teacher_sha256"], label_identity=manifest["identity"],
                       warmup_step=warmup_step, action_step=action_step,
                       global_step=warmup_step+action_step,
                       parameters={n:p.detach().cpu() for n,p in params.items()},
                       ema={n:v.cpu() for n,v in ema.items()}, optimizer=optimizer.state_dict(),
                       cursor=cursor.state_dict(), rng=rt.rng_state(),
                       lr=learning_rates, utility_rms=manifest["rms"])
        rt.save_checkpoint(checkpoints, payload, permanent)
        if permanent and (action_step in (5000,10000,15000,20000) or permanent == "warmup_epoch_001.pt"):
            archive = Path(config["archive"])
            archive.mkdir(parents=True, exist_ok=True)
            target = archive/permanent
            if not target.exists():
                shutil.copy2(checkpoints/permanent, target.with_suffix(".tmp"))
                os.replace(target.with_suffix(".tmp"), target)
        rt.event(output, "checkpoint", warmup_step=warmup_step, action_step=action_step, permanent=permanent)

    start = time.monotonic()
    start_step = warmup_step+action_step
    while action_step < config["action_updates"]:
        warmup = warmup_step < warmup_updates
        model.set_phase("warmup" if warmup else "stage2")
        learning_rates = rt.learning_rates(action_step, config["action_updates"], warmup)
        for group in optimizer.param_groups:
            group["lr"] = learning_rates[group["role"]]
        ids = cursor.take() if warmup else cursor.take_full()
        optimizer.zero_grad(set_to_none=True)
        metrics = np.zeros(3, dtype=np.float64)
        for offset in range(0, len(ids), config["micro_batch_size"]):
            selected = ids[offset:offset+config["micro_batch_size"]]
            obs, actions, p_mask, l_mask = data.batch(selected)
            features = model.encode_observation(obs, p_mask, l_mask)
            target = torch.tensor(np.asarray(values[selected]), device="cuda") / rms
            if warmup:
                model.prepare(features)
                aloss = floss = torch.zeros((), device="cuda")
            else:
                context = model.context_cache(features)
                noise = torch.randn_like(actions, dtype=model.embed_dtype)
                times = sample_time(len(actions), actions.device, model.embed_dtype)
                aloss = model.action_loss(context, actions, noise, times).mean()
                future = obs.tactile_world_future_latents
                if future is None:
                    raise ValueError("Stage2 requires the immutable pooled future-T3 cache")
                floss = model.future_loss(context, future)
            uloss = (model.last_utility-target).square().mean()
            loss = uloss if warmup else aloss + .01*floss + config["utility_loss_weight"]*uloss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            weight = len(selected)/len(ids)
            (loss*weight).backward()
            metrics += weight*np.array([float(aloss.detach()),float(floss.detach()),float(uloss.detach())])
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite training gradient")
        optimizer.step()
        with torch.no_grad():
            for name, parameter in params.items():
                ema[name].lerp_(parameter, 1-config["ema_decay"])
        if warmup:
            warmup_step += 1
        else:
            action_step += 1
        total_step = warmup_step+action_step
        if total_step % config["log_every"] == 0 or total_step == 1 or (not warmup and action_step == 1):
            rt.event(output, "train", phase="warmup" if warmup else "stage2", warmup_step=warmup_step,
                     action_step=action_step, global_step=total_step, action_loss=metrics[0],
                     future_loss=metrics[1], utility_loss=metrics[2], grad_norm=float(norm),
                     updates_per_second=(total_step-start_step)/(time.monotonic()-start),
                     learning_rates=learning_rates, vram_peak=torch.cuda.max_memory_allocated())
        permanent = None
        if warmup and warmup_step == warmup_updates:
            permanent = "warmup_epoch_001.pt"
        elif not warmup and (action_step % config["periodic_every"] == 0 or action_step == config["action_updates"]):
            permanent = f"action_step_{action_step:07d}.pt"
        reached_limit = limit is not None and total_step-start_step >= limit
        if permanent or total_step % config["save_every"] == 0 or rt.stopping() or reached_limit:
            save(permanent)
        if rt.stopping() or reached_limit:
            return
    rt.atomic_json(output/"COMPLETE.json", dict(identity=identity, action_step=action_step,
                                              warmup_step=warmup_step))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", choices=("preflight", "labels", "train"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    rt.install_signals()
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each task worker requires exactly one allocated CUDA device")
    marker = output/"TEACHER_VERIFIED.json"
    weight = Path(config["teacher"])/"actor/model_state_dict/full_weights.pt"
    stat = weight.stat()
    receipt = dict(path=str(weight), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if marker.exists() and json.loads(marker.read_text()).get("file") == receipt:
        config["teacher_sha256"] = json.loads(marker.read_text())["sha256"]
    else:
        config["teacher_sha256"] = rt.digest(weight)
        rt.atomic_json(marker, dict(file=receipt, sha256=config["teacher_sha256"]))
    data = NativeData(config, future=args.mode=="train")
    sources = [{"episode":i,"size":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns,
                "frames":data.raw.episode_lengths[i]} for i,p in data.raw.episode_paths.items()]
    config["data_identity"] = rt.fingerprint(sources)
    config["norm_sha256"] = rt.digest(Path(config["teacher"])/"norm_stats.json")
    config["tokenizer_sha256"] = rt.digest(config["tokenizer"])
    model = load_teacher(config)
    if args.mode == "preflight" or not (output/"PREFLIGHT.json").exists():
        model = preflight(model, data, config, output)
    else:
        check = json.loads((output/"PREFLIGHT.json").read_text())
        if check["source_id"] != config["source_id"] or check["teacher_sha256"] != config["teacher_sha256"]:
            raise ValueError("Preflight belongs to another source/teacher")
        model = attach(model, config)
    if args.mode == "preflight":
        return
    manifest = labels(model, data, config, output)
    if args.mode == "labels" or rt.stopping():
        return
    train(model, data, config, output, manifest, args.limit)


if __name__ == "__main__":
    main()
