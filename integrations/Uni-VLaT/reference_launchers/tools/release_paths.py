"""Resolve release paths without relying on a training-server layout."""
import os
from pathlib import Path


def workspace_root():
    value = os.environ.get("UNIVLAT_WORKSPACE")
    if not value:
        raise RuntimeError("Set UNIVLAT_WORKSPACE to the directory containing data/ and models/.")
    root = Path(value).expanduser().resolve()
    dataset_root = root / "data"
    configured = os.environ.get("HF_LEROBOT_HOME")
    if configured and Path(configured).expanduser().resolve() != dataset_root:
        raise RuntimeError("HF_LEROBOT_HOME must match UNIVLAT_WORKSPACE/data.")
    os.environ["HF_LEROBOT_HOME"] = str(dataset_root)
    return root


def openpi_repo():
    default = Path(__file__).resolve().parents[2] / "training/openpi"
    repo = Path(os.environ.get("OPENPI_REPO", str(default))).expanduser().resolve()
    if not (repo / "src/openpi/training/config.py").is_file():
        raise RuntimeError(f"OpenPI source not found: {repo}")
    return repo
