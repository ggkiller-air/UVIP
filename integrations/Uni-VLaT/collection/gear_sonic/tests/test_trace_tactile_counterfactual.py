import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_trace_tactile_counterfactual.py"
)
SPEC = importlib.util.spec_from_file_location("trace_tactile_counterfactual", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TraceTactileCounterfactualTest(unittest.TestCase):
    def records(self):
        result = []
        for index, value in enumerate((0, 100, 200, 100)):
            tactile = {
                device: np.full(256, value, dtype=np.uint8)
                for device in MODULE.TACTILE_DEVICES
            }
            result.append({"time_ns": index * 100_000_000, "tactile": tactile})
        return result

    def test_restore_tree(self):
        payload = {
            "a": np.arange(3, dtype=np.float32),
            "b": np.ones((1, 1, 2), dtype=np.uint8),
        }
        metadata = {
            "array_paths": {
                "a": "observation/q",
                "b": "observation/tactile/vest",
            },
            "scalars": {"observation/timestamps": 1.25},
        }
        restored = MODULE.restore_tree(payload, metadata, "observation")
        np.testing.assert_array_equal(restored["q"], payload["a"])
        np.testing.assert_array_equal(restored["tactile"]["vest"], payload["b"])
        self.assertEqual(restored["timestamps"], 1.25)

    def test_segments_do_not_bridge_gaps(self):
        self.assertEqual(
            MODULE.contiguous_segments([1, 2, 3, 7, 8, 12, 13, 14], 3),
            [[1, 2, 3], [12, 13, 14]],
        )

    def test_causal_filters_have_expected_shape_and_do_not_look_ahead(self):
        records = self.records()
        ema = MODULE.causal_ema(records, 0.25)
        median = MODULE.causal_median(records, 3)
        self.assertEqual(ema[0]["vest"].shape, (256,))
        self.assertEqual(ema[0]["vest"].dtype, np.uint8)
        self.assertEqual(int(ema[0]["vest"][0]), 0)
        self.assertGreater(int(ema[1]["vest"][0]), 0)
        self.assertLess(int(ema[1]["vest"][0]), 100)
        self.assertEqual(int(median[0]["vest"][0]), 0)
        self.assertEqual(int(median[1]["vest"][0]), 50)
        self.assertEqual(int(median[2]["vest"][0]), 100)

    def test_paired_effect_cancels_identical_outputs(self):
        raw = np.ones((2, 3, 40, 64), dtype=np.float32)
        same = MODULE.summarize_effect(raw, raw.copy())
        self.assertEqual(same["paired_effect_rms"], 0.0)
        changed = MODULE.summarize_effect(raw, raw + 0.5)
        self.assertAlmostEqual(changed["paired_effect_rms"], 0.5)


if __name__ == "__main__":
    unittest.main()
