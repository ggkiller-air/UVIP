"""Verify L1 mask interventions, baseline parity and exact mask-RNG continuation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zarr")
from omegaconf import OmegaConf

from adavip.manifeel.full_sensor_schema import SENSOR_KEYS, condition_presence
from adavip.manifeel.l1_dropout import L1DropoutWorkspace
from adavip.manifeel.language_conditioning_workspace import LanguageConditioningWorkspace
from test_language_conditioning import data_args, small_config


def dropout_config(data_args: dict, output: Path) -> object:
    """Use the real dropout implementation with a small policy and real Zarr loader."""
    cfg = small_config(data_args, output)
    cfg._target_ = "adavip.manifeel.l1_dropout.L1DropoutWorkspace"
    cfg.policy.obs_encoder._target_ = "adavip.manifeel.l1_dropout.L1DropoutObsEncoder"
    cfg.policy.full_input_probability = 0.9
    return cfg


def test_full_input_exactly_matches_original_l1(data_args: dict, tmp_path: Path) -> None:
    original = LanguageConditioningWorkspace(small_config(data_args, tmp_path / "original"))
    changed = L1DropoutWorkspace(dropout_config(data_args, tmp_path / "dropout"))
    assert dict(original.model.named_parameters()).keys() == dict(changed.model.named_parameters()).keys()
    for name, value in original.model.named_parameters():
        torch.testing.assert_close(value, dict(changed.model.named_parameters())[name], rtol=0, atol=0)
    observations = {key: torch.randn(2, 2, *entry["shape"]) for key, entry in
                    data_args["shape_meta"]["obs"].items()}
    observations["task_embedding"][:] = observations["task_embedding"][:, :1].clone()
    expected = original.model.obs_encoder(observations)
    torch.testing.assert_close(changed.model.obs_encoder(observations), expected, rtol=0, atol=0)
    torch.testing.assert_close(changed.model.obs_encoder(observations, torch.ones(2, 7, dtype=torch.bool)),
                               expected, rtol=0, atol=0)


def test_all_nine_masks_remove_information_and_gradients(data_args: dict, tmp_path: Path) -> None:
    workspace = L1DropoutWorkspace(dropout_config(data_args, tmp_path / "masks"))
    encoder = workspace.model.obs_encoder
    presence = torch.from_numpy(condition_presence())[1:]
    observations = {key: torch.randn(9, 2, *entry["shape"], requires_grad=True)
                    for key, entry in data_args["shape_meta"]["obs"].items()}
    # Language is a constant instruction within each window.
    observations["task_embedding"] = torch.randn(9, 1, 4).expand(-1, 2, -1).clone().requires_grad_()
    changed = {key: value.detach().clone() for key, value in observations.items()}
    for column, key in enumerate(SENSOR_KEYS):
        changed[key][~presence[:, column]] += 20
    expected = encoder(observations, presence)
    torch.testing.assert_close(encoder(changed, presence), expected, rtol=0, atol=0)
    assert not torch.equal(encoder(changed), encoder(observations))
    expected.square().sum().backward()
    for column, key in enumerate(SENSOR_KEYS):
        assert observations[key].grad[~presence[:, column]].abs().sum() == 0
        assert observations[key].grad[presence[:, column]].abs().sum() > 0


@pytest.mark.parametrize("full_probability", [.9, .95])
def test_dropout_distribution_and_rng_isolation(data_args: dict, tmp_path: Path, full_probability) -> None:
    cfg = dropout_config(data_args, tmp_path / "rng")
    cfg.policy.full_input_probability = full_probability
    workspace = L1DropoutWorkspace(cfg)
    workspace._validate_input_protocol()
    rng = torch.get_rng_state().clone()
    ids = workspace._sample_training_conditions(100000, torch.device("cpu"))
    counts = torch.bincount(ids, minlength=10).double() / len(ids)
    torch.testing.assert_close(counts, workspace._dropout_probabilities, rtol=0, atol=0.003)
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("full_probability", [.9, .95])
def test_exact_dropout_optimizer_ema_resume(data_args: dict, tmp_path: Path, full_probability) -> None:
    cfg = dropout_config(data_args, tmp_path / "complete")
    cfg.policy.full_input_probability = full_probability
    cfg.runtime.archive_dir = str(tmp_path / "complete_archive")
    complete = L1DropoutWorkspace(cfg, cfg.output_dir)
    complete.run()
    stopped_cfg = dropout_config(data_args, tmp_path / "stopped")
    stopped_cfg.policy.full_input_probability = full_probability
    stopped_cfg.runtime.archive_dir = str(tmp_path / "resumed_archive")
    stopped_cfg.runtime.stop_after_steps = 3
    stopped = L1DropoutWorkspace(stopped_cfg, stopped_cfg.output_dir)
    stopped.run()
    resumed_cfg = copy.deepcopy(stopped_cfg)
    resumed_cfg.runtime.stop_after_steps = 0
    resumed_cfg.resume = str(Path(stopped_cfg.output_dir) / "checkpoints/latest.ckpt")
    resumed = L1DropoutWorkspace(resumed_cfg, resumed_cfg.output_dir)
    resumed.run()
    assert complete.global_step == resumed.global_step == 18
    assert complete.cumulative_task_counts == resumed.cumulative_task_counts
    for attr in ("model", "ema_model"):
        for name, value in getattr(complete, attr).state_dict().items():
            torch.testing.assert_close(value, getattr(resumed, attr).state_dict()[name], rtol=0, atol=0)
    for index, state in complete.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, resumed.optimizer.state_dict()["state"][index][name], rtol=0, atol=0)
    assert torch.equal(complete._noise_generator.get_state(), resumed._noise_generator.get_state())
    assert torch.equal(complete._dropout_generator.get_state(), resumed._dropout_generator.get_state())
    assert (Path(resumed_cfg.output_dir) / "checkpoints/epoch2.ckpt").exists()
    fixed = Path(resumed_cfg.output_dir) / "checkpoints/epoch2.ckpt"
    archive = Path(resumed_cfg.runtime.archive_dir) / "epoch2.ckpt"
    assert archive.read_bytes() == fixed.read_bytes()
    assert not archive.samefile(fixed)
    # Reconcile an interrupted archive copy without retraining or changing weights.
    archive.unlink()
    archive.with_suffix(".partial").write_bytes(b"interrupted")
    resumed._archive_fixed_checkpoints()
    assert archive.read_bytes() == fixed.read_bytes()
    assert not archive.with_suffix(".partial").exists()


def test_formal_config() -> None:
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/manifeel/train_l1_dropout.yaml")
    assert cfg.variant == "l1" and cfg.policy.full_input_probability == 0.9
    assert cfg.dataloader.batch_size == 64 and cfg.training.num_epochs == 500
    assert list(cfg.training.checkpoint_epochs) == [50, 100, 200, 300, 400, 500]


def test_epoch_stop_preserves_1000_epoch_prefix_and_resume(data_args: dict, tmp_path: Path) -> None:
    cfg = dropout_config(data_args, tmp_path / "epoch_stop")
    cfg.policy.full_input_probability = .95
    cfg.training.num_epochs = 1000
    cfg.runtime.stop_after_epochs = 2
    cfg.runtime.archive_dir = str(tmp_path / "epoch_archive")
    bounded = L1DropoutWorkspace(cfg, cfg.output_dir)
    bounded.run()
    output = Path(cfg.output_dir)
    assert bounded.epoch == 2 and bounded.global_step == 18 and bounded.batch_in_epoch == 0
    assert not (output / "SAFE_STOP.json").exists()
    assert json.loads((output / "COMPLETE.json").read_text()) == {
        "epochs": 2, "updates": 18, "schedule_epochs": 1000, "stop_after_epochs": 2}
    for epoch in (1, 2):
        fixed = output / "checkpoints" / f"epoch{epoch}.ckpt"
        assert fixed.read_bytes() == (Path(cfg.runtime.archive_dir) / fixed.name).read_bytes()

    reference_cfg = copy.deepcopy(cfg)
    reference_cfg.output_dir = str(tmp_path / "unbounded_prefix")
    reference_cfg.runtime.archive_dir = str(tmp_path / "reference_archive")
    reference_cfg.runtime.stop_after_epochs = 0
    reference_cfg.runtime.stop_after_steps = 18
    reference = L1DropoutWorkspace(reference_cfg, reference_cfg.output_dir)
    reference.run()

    interrupted_cfg = copy.deepcopy(cfg)
    interrupted_cfg.output_dir = str(tmp_path / "interrupted")
    interrupted_cfg.runtime.archive_dir = str(tmp_path / "resumed_archive")
    interrupted_cfg.runtime.stop_after_steps = 3
    interrupted = L1DropoutWorkspace(interrupted_cfg, interrupted_cfg.output_dir)
    interrupted.run()
    interrupted_cfg.runtime.stop_after_steps = 0
    interrupted_cfg.resume = str(Path(interrupted_cfg.output_dir) / "checkpoints/latest.ckpt")
    resumed = L1DropoutWorkspace(interrupted_cfg, interrupted_cfg.output_dir)
    resumed.run()
    assert resumed.epoch == 2 and resumed.global_step == 18
    for other in (reference, resumed):
        for attr in ("model", "ema_model"):
            for name, value in getattr(bounded, attr).state_dict().items():
                torch.testing.assert_close(value, getattr(other, attr).state_dict()[name], rtol=0, atol=0)
        assert bounded.optimizer.param_groups[0]["lr"] == other.optimizer.param_groups[0]["lr"]
        for index, state in bounded.optimizer.state_dict()["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, other.optimizer.state_dict()["state"][index][name], rtol=0, atol=0)
        assert torch.equal(bounded._dropout_generator.get_state(), other._dropout_generator.get_state())
        assert torch.equal(bounded._noise_generator.get_state(), other._noise_generator.get_state())
    # Resubmission of a complete checkpoint performs no further optimizer updates.
    completed_resume = L1DropoutWorkspace(interrupted_cfg, interrupted_cfg.output_dir)
    completed_resume.run()
    assert completed_resume.global_step == 18 and completed_resume.epoch == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Normalizer device regression requires CUDA")
def test_preflight_cuda_normalizer_and_no_updates(data_args: dict, tmp_path: Path) -> None:
    from scripts.manifeel.train_l1_dropout import preflight
    import json

    cfg = dropout_config(data_args, tmp_path / "gpu_preflight")
    cfg.dataloader.batch_size = 64
    Path(cfg.output_dir).mkdir()
    workspace = L1DropoutWorkspace(cfg, cfg.output_dir)
    initial = {name: value.detach().cpu().clone() for name, value in workspace.model.named_parameters()}
    mask_rng = workspace._dropout_generator.get_state().clone()
    torch.cuda.get_rng_state(0)
    cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
    preflight(workspace)
    assert all(parameter.device == workspace.model.device for parameter in workspace.model.normalizer.parameters())
    for name, value in workspace.model.named_parameters():
        if name in initial:
            torch.testing.assert_close(value.detach().cpu(), initial[name], rtol=0, atol=0)
    assert not workspace.optimizer.state
    assert workspace.global_step == workspace.ema_step == 0
    assert torch.equal(mask_rng, workspace._dropout_generator.get_state())
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(0))
    report = json.loads((Path(cfg.output_dir) / "preflight.json").read_text())
    assert report["batch_size"] == 64
    assert report["passed"] and report["normalizer_device"] == "cuda:0"
    assert report["normalized_observation_device"] == "cuda:0"
