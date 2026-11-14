#!/usr/bin/env python3
"""Benchmark whether future tactile observations are predictable offline."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gear_sonic.utils.tactile_predictability import (
    build_windows,
    episode_paths,
    fit_standardizer,
    load_episode,
    model_inputs,
    persistence_prediction,
    prediction_metrics,
    split_episode_indices,
)


class Predictor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int):
        super().__init__()
        output = nn.Linear(hidden_dim, output_dim)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            output,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/hug_merged_clean"))
    parser.add_argument(
        "--representations", default="summary,axial,exact", help="Comma-separated targets"
    )
    parser.add_argument(
        "--models", default="tactile,action,state_action", help="Comma-separated model inputs"
    )
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--deadband", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--vision-weights",
        type=Path,
        default=Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    )
    parser.add_argument("--vision-batch-size", type=int, default=192)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _video_path(dataset: Path, eye: str, episode_index: int) -> Path:
    return (
        dataset
        / "videos"
        / "chunk-000"
        / f"observation.images.{eye}"
        / f"episode_{episode_index:06d}.mp4"
    )


def _encode_image_batch(
    images: list[np.ndarray], encoder: nn.Module, device: torch.device
) -> np.ndarray:
    array = np.stack(
        [cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA) for image in images]
    )
    tensor = torch.from_numpy(array[..., ::-1].copy()).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(0, 3, 1, 2).div_(255.0)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), device=device)[:, None, None]
    with torch.inference_mode():
        encoded = encoder((tensor - mean) / std).mean(dim=(2, 3))
    return encoded.float().cpu().numpy()


def extract_episode_vision(
    dataset: Path,
    episode_index: int,
    expected_frames: int,
    encoder: nn.Module,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    captures = [
        cv2.VideoCapture(str(_video_path(dataset, eye, episode_index)))
        for eye in ("ego_view_left", "ego_view_right")
    ]
    if not all(capture.isOpened() for capture in captures):
        raise RuntimeError(f"episode {episode_index}: could not open stereo videos")
    chunks: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    pairs = 0
    try:
        while pairs < expected_frames:
            frames = [capture.read() for capture in captures]
            if not all(ok for ok, _image in frames):
                raise RuntimeError(
                    f"episode {episode_index}: video ended at {pairs}/{expected_frames}"
                )
            pending.extend(image for _ok, image in frames)
            pairs += 1
            if len(pending) >= batch_size * 2 or pairs == expected_frames:
                encoded = _encode_image_batch(pending, encoder, device)
                chunks.append(encoded.reshape(-1, 2, encoded.shape[-1]))
                pending.clear()
    finally:
        for capture in captures:
            capture.release()
    return np.concatenate(chunks, axis=0).reshape(expected_frames, -1)


def prepare_vision_features(
    dataset: Path,
    episodes,
    output: Path,
    weights: Path,
    device: torch.device,
    batch_size: int,
) -> dict[int, np.ndarray]:
    from torchvision.models import alexnet

    if not weights.is_file():
        raise FileNotFoundError(f"vision weights not found: {weights}")
    model = alexnet(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    encoder = model.features.to(device).eval()
    cache = output / "vision_alexnet_pool"
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    for position, episode in enumerate(episodes, 1):
        path = cache / f"episode_{episode.index:06d}.npy"
        if path.is_file():
            features = np.load(path)
        else:
            features = extract_episode_vision(
                dataset,
                episode.index,
                episode.frames,
                encoder,
                device,
                batch_size,
            )
            np.save(path, features.astype(np.float16))
        if features.shape != (episode.frames, 512):
            expected = (episode.frames, 512)
            raise ValueError(f"{path}: vision shape {features.shape}, expected {expected}")
        result[episode.index] = features.astype(np.float32)
        print(
            f"  vision {position:02d}/{len(episodes):02d} episode={episode.index:06d}",
            flush=True,
        )
    del encoder, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def vision_inputs(windows, by_episode: dict[int, np.ndarray]) -> np.ndarray:
    features = np.empty((len(windows), 512), dtype=np.float32)
    for episode_index in np.unique(windows.episode_index):
        selected = windows.episode_index == episode_index
        features[selected] = by_episode[int(episode_index)][windows.frame_index[selected]]
    return features


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    device: torch.device,
    hidden_dim: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
) -> tuple[Predictor, list[dict[str, float]]]:
    output_shape = train_y.shape[1:]
    model = Predictor(train_x.shape[1], int(np.prod(output_shape)), hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    train_data = TensorDataset(
        torch.from_numpy(train_x), torch.from_numpy(train_y.reshape(len(train_y), -1))
    )
    val_data = TensorDataset(
        torch.from_numpy(val_x), torch.from_numpy(val_y.reshape(len(val_y), -1))
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    best_loss = float(np.mean(np.square(val_y, dtype=np.float64)))
    best_state = deepcopy(model.state_dict())
    stale = 0
    history: list[dict[str, float]] = [
        {"epoch": 0, "train_mse": float("nan"), "val_mse": best_loss}
    ]
    print(f"    epoch 00: persistence val={best_loss:.7f}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for features, target in train_loader:
            features = features.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = torch.mean((prediction - target) ** 2)
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach()) * len(features)
            train_count += len(features)
        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.inference_mode():
            for features, target in val_loader:
                features = features.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                loss = torch.mean((model(features) - target) ** 2)
                val_total += float(loss) * len(features)
                val_count += len(features)
        train_loss = train_total / train_count
        val_loss = val_total / val_count
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        print(f"    epoch {epoch:02d}: train={train_loss:.7f} val={val_loss:.7f}", flush=True)
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_state = deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def predict(
    model: nn.Module,
    features: np.ndarray,
    output_shape: tuple[int, ...],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(features)),
        batch_size=batch_size * 2,
        shuffle=False,
    )
    chunks = []
    model.eval()
    with torch.inference_mode():
        for (batch,) in loader:
            chunks.append(model(batch.to(device)).float().cpu().numpy())
    return np.concatenate(chunks, axis=0).reshape(len(features), *output_shape)


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    selected_device = (
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    device = torch.device(selected_device)
    dataset = args.dataset.expanduser().resolve()
    paths = episode_paths(dataset)
    episodes = [load_episode(path) for path in paths]
    by_index = {episode.index: episode for episode in episodes}
    splits = split_episode_indices(list(by_index), seed=args.seed)
    split_episodes = {
        name: [by_index[index] for index in indices]
        for name, indices in splits.items()
    }
    action_stats = fit_standardizer(split_episodes["train"], "action")
    state_stats = fit_standardizer(split_episodes["train"], "state")
    output = args.output
    if output is None:
        output = REPO_ROOT / "outputs" / "tactile_predictability" / dataset.name
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "dataset": str(dataset),
        "output": str(output),
        "device_resolved": str(device),
        "splits": splits,
        "source_files": [str(path) for path in paths],
    }
    config["representations"] = [
        item.strip() for item in args.representations.split(",") if item.strip()
    ]
    config["models"] = [
        item.strip() for item in args.models.split(",") if item.strip()
    ]
    report: dict[str, object] = {"config": config, "results": {}}
    started = time.time()
    print(f"dataset={dataset} episodes={len(episodes)} device={device}")
    print("READ-ONLY source: derived reports are written outside the dataset.")
    vision_by_episode = None
    vision_stats = None
    if "multimodal" in config["models"]:
        print("\nextracting frozen stereo AlexNet features", flush=True)
        vision_by_episode = prepare_vision_features(
            dataset,
            episodes,
            output,
            args.vision_weights.expanduser().resolve(),
            device,
            args.vision_batch_size,
        )
        train_vision = np.concatenate(
            [vision_by_episode[episode.index] for episode in split_episodes["train"]]
        ).astype(np.float64)
        vision_mean = train_vision.mean(axis=0).astype(np.float32)
        vision_std = np.maximum(train_vision.std(axis=0), 1e-4).astype(np.float32)
        vision_stats = (vision_mean, vision_std)
        del train_vision
    for representation in config["representations"]:
        print(f"\n[target={representation}] building episode-safe windows", flush=True)
        windows = {
            name: build_windows(
                values,
                representation,
                history=args.history,
                horizon=args.horizon,
                deadband=args.deadband,
                top_k=args.top_k,
            )
            for name, values in split_episodes.items()
        }
        baseline_pred = persistence_prediction(windows["test"])
        baseline_metrics = prediction_metrics(baseline_pred, windows["test"], representation)
        target_report: dict[str, object] = {
            "feature_dim": int(windows["train"].target_future.shape[-1]),
            "samples": {name: len(value) for name, value in windows.items()},
            "persistence": baseline_metrics,
            "models": {},
        }
        print(f"  persistence test mse={baseline_metrics['mse']:.7f}")
        for model_kind in config["models"]:
            print(f"  [{model_kind}]", flush=True)
            x = {
                name: model_inputs(
                    value,
                    model_kind,
                    action_stats=action_stats,
                    state_stats=state_stats,
                )
                for name, value in windows.items()
            }
            if model_kind == "multimodal":
                if vision_by_episode is None or vision_stats is None:
                    raise RuntimeError("multimodal model requires prepared vision features")
                vision_mean, vision_std = vision_stats
                x = {
                    name: np.concatenate(
                        (
                            value,
                            (vision_inputs(windows[name], vision_by_episode) - vision_mean)
                            / vision_std,
                        ),
                        axis=1,
                    ).astype(np.float32, copy=False)
                    for name, value in x.items()
                }
            train_base = persistence_prediction(windows["train"])
            val_base = persistence_prediction(windows["val"])
            model, train_history = train_model(
                x["train"],
                windows["train"].target_future - train_base,
                x["val"],
                windows["val"].target_future - val_base,
                device=device,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
            )
            residual = predict(
                model,
                x["test"],
                windows["test"].target_future.shape[1:],
                device,
                args.batch_size,
            )
            prediction = baseline_pred + residual
            metrics = prediction_metrics(prediction, windows["test"], representation)
            relative = 1.0 - float(metrics["mse"]) / max(
                float(baseline_metrics["mse"]), 1e-12
            )
            metrics["relative_mse_improvement_vs_persistence"] = relative
            print(
                f"    test mse={metrics['mse']:.7f} "
                f"improvement={relative:+.2%} "
                f"contact_f1={metrics['contact_f1']:.4f}",
                flush=True,
            )
            target_report["models"][model_kind] = {
                "input_dim": int(x["train"].shape[1]),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "history": train_history,
                "test": metrics,
            }
            del model, prediction, residual, train_base, val_base, x
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["results"][representation] = target_report
        del windows
    report["elapsed_seconds"] = time.time() - started
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nreport={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
