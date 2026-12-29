"""Run with python -m unittest test_offline from this directory."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from check import HERE, check, check_sources, read, verify
from infer import Policy, normalize


class TestOffline(unittest.TestCase):
    def test_pi05_cached_attention(self):
        # 16 action queries attend to both prefix keys and their own keys.
        from pi05 import JointLayer

        q = torch.randn(1, 8, 16, 256)
        k = torch.randn(1, 1, 48, 256)
        v = torch.randn_like(k)
        actual = JointLayer.attend(q, k, v)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat(1, 8, 1, 1), v.repeat(1, 8, 1, 1)
        )
        torch.testing.assert_close(actual, expected.transpose(1, 2).reshape(1, 16, 2048))

    def test_snapshot(self):
        check_sources()
        paths = read(HERE / "weights.json")
        for task in ("pick_and_place_bottle", "peg_insertion"):
            for method, step in (("pi05", 5), ("trex", 10)):
                for i in range(1, 11):
                    key = f"{task}/{method}/epoch-{step * i:04d}/"
                    files = [p for p in paths if p.startswith(key)]
                    self.assertEqual(len(files), 6)
                    self.assertEqual(sum(p.endswith(".safetensors") for p in files), 4)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            epoch = Path(directory) / "peg_insertion/trex/epoch-0010"
            with self.assertRaises(FileNotFoundError):
                check(epoch)
            with self.assertRaises(ValueError):
                check(epoch.parent / "epoch-0005")
            p = Path(directory) / "damaged"
            p.write_bytes(b"oops")
            with self.assertRaises(ValueError):
                verify(p, "0" * 64, 4)

    def test_trex_hardware_order_and_raw_history(self):
        p = Policy.__new__(Policy)
        p.trex = True
        p.device = "cpu"
        p.cfg = {"finger_order": [4, 3, 2, 1, 0]}
        offset = np.arange(5, dtype=np.float32)[:, None]
        p.stats = {
            "f6": {"q01": offset, "q99": offset + 2},
            "action": {"q01": [-1] * 29, "q99": [3] * 29},
        }
        obs = {
            "history": np.zeros((16, 5, 6), np.float32),
            "deform": np.zeros((5, 240, 240), np.uint8),
        }
        obs["history"][-1] = offset * 1.25
        obs["deform"][4] = 255

        class Capture:
            def fast(self, cache, current, hist, deform):
                self.args = current, hist, deform
                return torch.zeros(16, 29)

        p.model = Capture()
        result = p.fast(None, obs)
        current, history, deform = p.model.args
        np.testing.assert_array_equal(current[0, :, 0], [0, -0.25, -0.5, -0.75, -1])
        np.testing.assert_array_equal(history[0, -1, :, 0], [5, 3.75, 2.5, 1.25, 0])
        np.testing.assert_array_equal(deform[0, :, 0, 0, 0], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(result, np.ones((16, 29)))
        obs["history"][0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            p.fast(None, obs)

    def test_camera_and_range(self):
        p = Policy.__new__(Policy)
        p.cfg = {"cameras": ["ego", "wrist"]}
        with self.assertRaises(KeyError):
            p.images({"ego": np.zeros((360, 640, 3), np.uint8)})
        np.testing.assert_array_equal(
            normalize(np.array([-8, 2, 5]), {"q01": 1, "q99": 3}), [-1, 0, 1]
        )


if __name__ == "__main__":
    unittest.main()
