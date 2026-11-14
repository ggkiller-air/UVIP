"""Dependency-free checks for target modes, paths, and verification gates."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = load("release_finetune_config", "training/gr00t/gr00t/configs/finetune_config.py")
paths = load("release_paths", "reference_launchers/tools/release_paths.py")
verifier = load("verify_dataset", "tools/verify_dataset.py")


class ReleaseTests(unittest.TestCase):
    def test_target_modes(self):
        for mode, global_delta, tactile_delta in [
            ("jepa", True, True),
            ("jepa_absolute", False, False),
            ("jepa_tactile_absolute", True, False),
        ]:
            with self.subTest(mode=mode):
                cfg = config.resolve_tactile_mode(
                    mode, use_tactile="notac", dream_state=False, dream_vision=False)
                actual = cfg.tactile_use_delta_targets
                if actual is None:
                    actual = cfg.use_delta_targets
                self.assertEqual((cfg.use_delta_targets, actual), (global_delta, tactile_delta))
                self.assertTrue(cfg.use_tactile_temporal)
                self.assertTrue(cfg.dream_state and cfg.dream_vision)

    def test_temporal_windows(self):
        modalities = {key: SimpleNamespace(delta_indices=[0]) for key in ("state", "video", "tactile")}
        config.configure_tactile_data_windows(
            modalities, config.NAMED_TACTILE_MODES["jepa_tactile_absolute"],
            dream_horizon=4, vision_horizon=4, tactile_history_length=4)
        self.assertEqual(modalities["tactile"].delta_indices, list(range(-3, 5)))
        self.assertEqual(modalities["state"].delta_indices, list(range(5)))

    def test_notac_removes_tactile(self):
        modalities = {key: SimpleNamespace(delta_indices=[0]) for key in ("state", "video", "tactile")}
        config.configure_tactile_data_windows(
            modalities, config.NAMED_TACTILE_MODES["notactile"],
            dream_horizon=4, vision_horizon=4)
        self.assertNotIn("tactile", modalities)
        self.assertEqual(modalities["video"].delta_indices, [0])

    def test_workspace_requires_explicit_path(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                paths.workspace_root()

    def test_workspace_rejects_dataset_mismatch(self):
        with patch.dict(os.environ, {"UNIVLAT_WORKSPACE": "/tmp/a", "HF_LEROBOT_HOME": "/tmp/b"}, clear=True):
            with self.assertRaises(RuntimeError):
                paths.workspace_root()

    def test_bundled_openpi(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(paths.openpi_repo(), ROOT / "training/openpi")

    def test_dataset_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            assets = root / "assets"
            dataset.mkdir()
            assets.mkdir()
            data = dataset / "sample.json"
            data.write_text("{}")
            manifest = assets / "dataset_manifest.json"
            manifest.write_text(json.dumps({"sample.json": {"bytes": 2, "sha256": verifier.digest(data)}}))
            self.assertEqual(verifier.verify(dataset, assets)["files"], 1)
            data.write_text("[]")
            with self.assertRaises(ValueError):
                verifier.verify(dataset, assets)
            self.assertFalse((assets / "REMOTE_DATASET_VERIFIED.json").exists())

    def test_dataset_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            (root / "dataset_manifest.json").write_text(json.dumps({"../secret": {"bytes": 0, "sha256": ""}}))
            with self.assertRaises(ValueError):
                verifier.verify(dataset, root)


if __name__ == "__main__":
    unittest.main()
