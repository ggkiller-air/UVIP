"""Reject shared training settings that differ from the original L1 protocol."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf


def validate_l1_training_protocol(cfg: object, baseline_path: Path | None = None) -> dict:
    """Compare resolved settings, allowing only the declared experimental branches."""
    if baseline_path is None:
        baseline_path = Path(__file__).resolve().parents[2] / "configs/manifeel/train_language_conditioning.yaml"
    baseline = OmegaConf.to_container(OmegaConf.load(baseline_path), resolve=True)
    actual = OmegaConf.to_container(cfg, resolve=True)
    fields = ("variant", "dataset_root", "task_embedding_path", "horizon", "n_obs_steps",
              "n_action_steps", "shape_meta", "optimizer", "ema", "dataloader",
              "val_dataloader", "training", "diagnostics", "runtime")
    expected = {key: baseline[key] for key in fields}
    expected["variant"] = "l1"
    protocol_variant = actual.get("protocol_variant", "original")
    if protocol_variant not in ("original", "l1_dropout05_e1000", "l1_dropout05_e1000_stop100"):
        raise ValueError("Unknown L1 training protocol variant")
    dense_dropout = protocol_variant in ("l1_dropout05_e1000", "l1_dropout05_e1000_stop100")
    if dense_dropout:
        expected["training"] = dict(expected["training"], num_epochs=1000,
            checkpoint_epochs=list(range(10, 101, 10)) + list(range(150, 1001, 50)))
        archive_dir = actual["runtime"].get("archive_dir")
        if not isinstance(archive_dir, str) or not Path(archive_dir).is_absolute():
            raise ValueError("Dense L1 dropout requires an absolute checkpoint archive directory")
        expected["runtime"] = dict(expected["runtime"], archive_dir=archive_dir)
        if protocol_variant == "l1_dropout05_e1000_stop100":
            expected["training"]["checkpoint_epochs"] = list(range(10, 1001, 10))
            expected["runtime"]["stop_after_epochs"] = 100
    errors = [key for key in fields if actual[key] != expected[key]]
    is_future = "experiment" in actual
    dataset = dict(actual["dataset"])
    policy = dict(actual["policy"])
    encoder = dict(policy["obs_encoder"])
    if is_future:
        if dense_dropout:
            errors.append("dropout protocol cannot use a Future branch")
        if actual["experiment"] not in ("B", "C", "D", "E") or actual["future"]["offset"] != 4:
            errors.append("future experiment")
        if dataset.pop("_target_") != "adavip.manifeel.stage1_future_dataset.Stage1FutureDataset":
            errors.append("dataset._target_")
        for key in ("experiment", "future_offset", "raw_resolution"):
            dataset.pop(key)
        dataset["_target_"] = baseline["dataset"]["_target_"]
        probability = 1.0
    else:
        if encoder["_target_"] != "adavip.manifeel.l1_dropout.L1DropoutObsEncoder":
            errors.append("policy.obs_encoder._target_")
        encoder["_target_"] = baseline["policy"]["obs_encoder"]["_target_"]
        probability = 0.95 if dense_dropout else 0.9
    if policy["full_input_probability"] != probability:
        errors.append("policy.full_input_probability")
    policy["full_input_probability"] = baseline["policy"]["full_input_probability"]
    policy["obs_encoder"] = encoder
    if dataset != baseline["dataset"]:
        errors.append("dataset")
    if policy != baseline["policy"]:
        errors.append("policy")
    if errors:
        raise ValueError("Original L1 protocol mismatch: " + ", ".join(errors))
    return {"matched": True, "baseline": str(baseline_path), "shared_fields": list(fields),
            "batch_size": actual["dataloader"]["batch_size"],
            "num_epochs": actual["training"]["num_epochs"],
            "base_lr": actual["optimizer"]["lr"],
            "checkpoint_epochs": actual["training"]["checkpoint_epochs"]}
