"""Upstream equivalence, removal semantics and uninterrupted USB continuation."""

import copy
import json
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf
from torch import nn
from diffusers import DDPMScheduler

from adavip.manifeel.usb_dropout import (
    USBDropoutEncoder, USBDropoutPolicy, USBDropoutWorkspace, USBUpstreamDataset, removal_conditions,
)
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from manifeel.dataset.manifeel_dataset_equidp import ManifeelDataset
from scripts.manifeel.train_usb_dropout import make_config, LAYOUTS, RATES


def tiny_config(tmp_path, layout="paper", rate=.2):
    cfg = make_config(layout, rate, tmp_path / "run", tmp_path / "archive")
    for entry in cfg.shape_meta.obs.values():
        if entry.type == "rgb":
            entry.shape = [3, 8, 8]
    cfg.policy.shape_meta = cfg.policy.obs_encoder.shape_meta = cfg.task.dataset.shape_meta = cfg.shape_meta
    cfg.policy.obs_encoder.rgb_model = {"_target_": "torch.nn.Sequential", "_args_": [
        {"_target_": "torch.nn.Conv2d", "in_channels": 3, "out_channels": 8, "kernel_size": 1},
        {"_target_": "torch.nn.AdaptiveAvgPool2d", "output_size": 1}, {"_target_": "torch.nn.Flatten"}]}
    cfg.policy.obs_encoder.use_group_norm = False
    cfg.policy.down_dims = [8, 16]
    cfg.policy.diffusion_step_embed_dim = 8
    cfg.policy.n_groups = 4
    cfg.policy.kernel_size = 3
    cfg.policy.noise_scheduler.num_train_timesteps = 10
    cfg.policy.num_inference_steps = 2
    cfg.training.device = "cpu"
    cfg.training.num_epochs = 10
    cfg.runtime.checkpoint_every_epochs = 2
    cfg.runtime.log_every_steps = 1
    cfg.dataloader.num_workers = cfg.val_dataloader.num_workers = 0
    return cfg


def batch_and_normalizer(cfg):
    normalizer = LinearNormalizer()
    for key in (*cfg.shape_meta.obs, "action"):
        normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    batch = {"obs": {key: torch.randn(3, 2, *entry.shape) for key, entry in cfg.shape_meta.obs.items()},
             "action": torch.randn(3, 16, 6)}
    return batch, normalizer


@pytest.mark.parametrize("layout", LAYOUTS)
def test_zero_dropout_is_exact_upstream_model_and_loss(tmp_path, layout):
    cfg = tiny_config(tmp_path, layout, 0.)
    torch.manual_seed(42)
    policy = hydra.utils.instantiate(cfg.policy)
    native_cfg = copy.deepcopy(cfg.policy)
    native_cfg.pop("dropout_probability")
    native_cfg._target_ = "diffusion_policy.policy.diffusion_unet_image_policy.DiffusionUnetImagePolicy"
    native_cfg.obs_encoder._target_ = "diffusion_policy.model.vision.multi_image_obs_encoder.MultiImageObsEncoder"
    torch.manual_seed(42)
    native = hydra.utils.instantiate(native_cfg)
    assert policy.state_dict().keys() == native.state_dict().keys()
    for key, value in native.state_dict().items():
        torch.testing.assert_close(value, policy.state_dict()[key], rtol=0, atol=0)
    batch, normalizer = batch_and_normalizer(cfg)
    native.set_normalizer(normalizer)
    policy.set_normalizer(normalizer)
    torch.manual_seed(99)
    expected = native.compute_loss(batch)
    torch.manual_seed(99)
    actual = policy.losses(batch, torch.zeros(3, dtype=torch.long))[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    policy.eval(); native.eval()
    torch.manual_seed(100)
    expected = native.predict_action(batch["obs"])["action"]
    torch.manual_seed(100)
    actual = policy.predict_action(batch["obs"])["action"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_removal_ignores_missing_images_for_both_frames_preserves_state(tmp_path, layout):
    cfg = tiny_config(tmp_path, layout)
    policy = hydra.utils.instantiate(cfg.policy)
    batch, normalizer = batch_and_normalizer(cfg)
    policy.set_normalizer(normalizer)
    names, masks = removal_conditions(policy.obs_encoder.rgb_keys)
    assert len(names) == (3 if layout == "paper" else 9)
    assert len(masks.unique(dim=0)) == len(masks)
    for condition in range(1, len(names)):
        changed = copy.deepcopy(batch)
        for i, key in enumerate(policy.obs_encoder.rgb_keys):
            if not masks[condition, i]:
                changed["obs"][key] += 100
        ids = torch.full((3,), condition)
        torch.manual_seed(22)
        original = policy.losses(batch, ids)
        torch.manual_seed(22)
        altered = policy.losses(changed, ids)
        torch.testing.assert_close(original, altered, rtol=0, atol=0)
    flat = {key: value.flatten(0, 1) for key, value in batch["obs"].items()}
    encoder = policy.obs_encoder
    encoder.presence = torch.zeros(6, len(encoder.rgb_keys), dtype=torch.bool)
    features = encoder(flat)
    assert torch.count_nonzero(features[:, :-7]) == 0
    torch.testing.assert_close(features[:, -7:], flat["state"], rtol=0, atol=0)
    encoder.presence = None


def test_all_eight_configs_and_independent_mask_rng(tmp_path):
    for layout in LAYOUTS:
        for rate in RATES:
            cfg = make_config(layout, rate, tmp_path)
            assert cfg.training.num_epochs == 1000
            assert cfg.dataloader.batch_size == 8 and cfg.optimizer.lr == 8e-5
            assert cfg.runtime.validate_every == cfg.runtime.checkpoint_every_steps == 0
            assert cfg.runtime.checkpoint_every_epochs == 100
            assert len(cfg.shape_meta.obs) == (3 if layout == "paper" else 7)
            policy = hydra.utils.instantiate(tiny_config(tmp_path, layout, rate).policy)
            before = torch.get_rng_state()
            ids = policy.sample_condition_ids(100000, torch.Generator().manual_seed(4))
            torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
            assert abs(float((ids != 0).float().mean()) - rate) < .004


def test_resume_no_evaluation_and_keep_all_periodic_checkpoints(tmp_path):
    cfg = tiny_config(tmp_path)
    path = tmp_path / "store"
    group = zarr.open_group(str(path), "w")
    group.create_group("meta").create_dataset("episode_ends", data=np.array([16, 32]))
    data = group.create_group("data")
    rng = np.random.default_rng(42)
    for key, entry in cfg.shape_meta.obs.items():
        shape = (8, 8, 3) if entry.type == "rgb" else (7,)
        data.create_dataset(key, data=rng.random((32, *shape), dtype=np.float32))
    data.create_dataset("action", data=rng.random((32, 6), dtype=np.float32))
    cfg.task.dataset.zarr_path = str(path)
    actual = hydra.utils.instantiate(cfg.task.dataset)
    official = ManifeelDataset(cfg.shape_meta, str(path), horizon=16, pad_before=1, pad_after=7,
                               val_ratio=.02, max_train_episodes=50)
    np.testing.assert_array_equal(actual.sampler.indices, official.sampler.indices)
    for key, value in official.get_normalizer().state_dict().items():
        torch.testing.assert_close(value, actual.get_normalizer().state_dict()[key], rtol=0, atol=0)
    first = USBDropoutWorkspace(cfg)
    first.run()
    split_cfg = copy.deepcopy(cfg)
    split_cfg.output_dir = str(tmp_path / "split")
    split_cfg.runtime.archive_dir = str(tmp_path / "split_archive")
    split = USBDropoutWorkspace(split_cfg)
    split.run(stop_after_steps=1)
    split_cfg.resume = str(tmp_path / "split/checkpoints/latest.ckpt")
    resumed = USBDropoutWorkspace(split_cfg)
    resumed.run()
    for branch in ("model", "ema_model"):
        for key, value in getattr(first, branch).state_dict().items():
            torch.testing.assert_close(value, getattr(resumed, branch).state_dict()[key], rtol=0, atol=0)
    for key, values in first.optimizer.state_dict()["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, resumed.optimizer.state_dict()["state"][key][name], rtol=0, atol=0)
    assert first.scheduler.state_dict() == resumed.scheduler.state_dict()
    torch.testing.assert_close(first.rng_state["condition"], resumed.rng_state["condition"], rtol=0, atol=0)
    records = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert not any(r["event"] == "validation" for r in records)
    assert {p.name for p in (tmp_path / "run/checkpoints").glob('*.ckpt')} == {
        "latest.ckpt", *[f"epoch{i}.ckpt" for i in range(2, 11, 2)]}
    assert len(list((tmp_path / "archive").glob('epoch*.ckpt'))) == 5


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("rate", [0., .05])
def test_epoch_stop_preserves_schedule_weights_and_resume(tmp_path, layout, rate):
    cfg = tiny_config(tmp_path, layout, rate)
    cfg.training.num_epochs = 1000
    cfg.runtime.stop_after_epochs = 6
    path = tmp_path / "store"
    group = zarr.open_group(str(path), "w")
    group.create_group("meta").create_dataset("episode_ends", data=np.array([16, 32]))
    data = group.create_group("data")
    rng = np.random.default_rng(42)
    for key, entry in cfg.shape_meta.obs.items():
        shape = (8, 8, 3) if entry.type == "rgb" else (7,)
        data.create_dataset(key, data=rng.random((32, *shape), dtype=np.float32))
    data.create_dataset("action", data=rng.random((32, 6), dtype=np.float32))
    cfg.task.dataset.zarr_path = str(path)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    epoch_steps = (len(dataset) + cfg.dataloader.batch_size - 1) // cfg.dataloader.batch_size
    stopped = USBDropoutWorkspace(cfg)
    stopped.run(dataset)
    assert stopped.epoch == 6 and stopped.batch_in_epoch == 0
    assert stopped.global_step == 6 * epoch_steps
    marker = json.loads((Path(cfg.output_dir) / "COMPLETE.json").read_text())
    assert marker["epoch"] == 6 and marker["schedule_epochs"] == 1000
    assert not (Path(cfg.output_dir) / "SAFE_STOP.json").exists()
    assert {p.name for p in (Path(cfg.output_dir) / "checkpoints").glob("*.ckpt")} == {
        "latest.ckpt", "epoch2.ckpt", "epoch4.ckpt", "epoch6.ckpt"}
    assert {p.name for p in Path(cfg.runtime.archive_dir).glob("*.ckpt")} == {
        "epoch2.ckpt", "epoch4.ckpt", "epoch6.ckpt"}

    reference_cfg = copy.deepcopy(cfg)
    reference_cfg.output_dir = str(tmp_path / "reference")
    reference_cfg.runtime.archive_dir = None
    reference_cfg.runtime.stop_after_epochs = 0
    reference = USBDropoutWorkspace(reference_cfg)
    reference.run(dataset, stop_after_steps=6 * epoch_steps)
    for branch in ("model", "ema_model"):
        for key, value in getattr(reference, branch).state_dict().items():
            torch.testing.assert_close(value, getattr(stopped, branch).state_dict()[key], rtol=0, atol=0)
    assert stopped.scheduler.state_dict() == reference.scheduler.state_dict()
    # Check the cosine portion, beyond the 500-update warmup, as well as the prefix.
    assert stopped.scheduler.lr_lambdas[0](600) == reference.scheduler.lr_lambdas[0](600)
    assert stopped.scheduler.lr_lambdas[0](epoch_steps * 1000) == 0

    cfg.resume = str(Path(cfg.output_dir) / "checkpoints/latest.ckpt")
    completed = USBDropoutWorkspace(cfg)
    completed.run(dataset)
    assert completed.global_step == 6 * epoch_steps
    cfg.runtime.stop_after_epochs = 7
    resumed = USBDropoutWorkspace(cfg)
    resumed.run(dataset)
    assert resumed.epoch == 7 and resumed.global_step == 7 * epoch_steps
    assert (Path(cfg.output_dir) / "checkpoints/epoch7.ckpt").exists()
    assert (Path(cfg.runtime.archive_dir) / "epoch7.ckpt").exists()


def test_dense_configs_keep_original_scientific_protocol(tmp_path):
    from adavip.manifeel.single_task_teacher_workspace import teacher_protocol
    for layout in LAYOUTS:
        for rate in [0., .05]:
            original = make_config(layout, rate, tmp_path / "old")
            dense = make_config(layout, rate, tmp_path / "new",
                                checkpoint_every_epochs=10, stop_after_epochs=100)
            assert teacher_protocol(dense) == teacher_protocol(original)
            assert dense.training.num_epochs == 1000
            assert dense.runtime.checkpoint_every_epochs == 10
            assert dense.runtime.stop_after_epochs == 100
