"""Prevent shared optimizer, scheduler, data and checkpoint settings from drifting."""

from pathlib import Path

import pytest

pytest.importorskip("omegaconf")
from omegaconf import OmegaConf

from scripts.manifeel.l1_training_protocol import validate_l1_training_protocol


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["train_l1_dropout.yaml", "train_stage1_future.yaml",
                                      "train_l1_dropout05.yaml", "train_l1_dropout05_stop100.yaml"])
def test_shared_protocol_matches_original(filename: str) -> None:
    cfg = OmegaConf.load(ROOT / "configs/manifeel" / filename)
    assert validate_l1_training_protocol(cfg)["matched"]


@pytest.mark.parametrize("override", ["dataloader.batch_size=32", "optimizer.lr=0.00004",
                                     "training.num_epochs=100", "training.lr_warmup_steps=1000",
                                     "training.checkpoint_epochs=[20,40,60,80,100]",
                                     "ema.max_value=0.99", "dataset.seed=43",
                                     "policy.num_inference_steps=50"])
def test_reject_shared_protocol_drift(override: str) -> None:
    cfg = OmegaConf.load(ROOT / "configs/manifeel/train_stage1_future.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([override]))
    with pytest.raises(ValueError, match="Original L1 protocol mismatch"):
        validate_l1_training_protocol(cfg)


def test_dense_dropout_schedule_and_baseline_comparison() -> None:
    cfg = OmegaConf.load(ROOT / "configs/manifeel/train_l1_dropout05.yaml")
    report = validate_l1_training_protocol(cfg)
    assert report["num_epochs"] == 1000 and report["batch_size"] == 64
    assert cfg.policy.full_input_probability == .95
    epochs = list(cfg.training.checkpoint_epochs)
    assert epochs == list(range(10, 101, 10)) + list(range(150, 1001, 50))
    assert len(epochs) == 28 and len(set(epochs)) == 28


@pytest.mark.parametrize("override", ["policy.full_input_probability=0.9", "training.num_epochs=500",
    "training.checkpoint_epochs=[10,20,100,1000]", "dataloader.batch_size=32",
    "optimizer.lr=0.00016", "runtime.stop_after_steps=40"])
def test_reject_dense_dropout_protocol_drift(override: str) -> None:
    cfg = OmegaConf.load(ROOT / "configs/manifeel/train_l1_dropout05.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([override]))
    with pytest.raises(ValueError, match="Original L1 protocol mismatch"):
        validate_l1_training_protocol(cfg)


def test_stop100_preserves_schedule_and_dense_checkpoints() -> None:
    cfg = OmegaConf.load(ROOT / "configs/manifeel/train_l1_dropout05_stop100.yaml")
    assert validate_l1_training_protocol(cfg)["num_epochs"] == 1000
    assert cfg.runtime.stop_after_epochs == 100 and cfg.resume is None
    assert list(cfg.training.checkpoint_epochs) == list(range(10, 1001, 10))
    for override in ("runtime.stop_after_epochs=101", "training.num_epochs=100",
                     "training.checkpoint_epochs=[10,100]", "runtime.stop_after_steps=111400"):
        with pytest.raises(ValueError, match="Original L1 protocol mismatch"):
            validate_l1_training_protocol(OmegaConf.merge(cfg, OmegaConf.from_dotlist([override])))
