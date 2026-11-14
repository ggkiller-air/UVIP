import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_trace_action_stabilizers.py"
SPEC = importlib.util.spec_from_file_location("trace_action_stabilizers", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TraceActionStabilizersTest(unittest.TestCase):
    def executed(self):
        return {
            "source": np.asarray(["policy"] * 5),
            "monotonic_time_ns": np.arange(5, dtype=np.int64) * 20_000_000,
        }

    def test_ema_is_causal_and_reduces_step(self):
        tokens = np.zeros((5, 64), dtype=np.float32)
        tokens[2:] = 1.0
        filtered = MODULE.causal_ema(tokens, self.executed(), 0.04)
        self.assertEqual(float(filtered[0, 0]), 0.0)
        self.assertEqual(float(filtered[1, 0]), 0.0)
        self.assertGreater(float(filtered[2, 0]), 0.0)
        self.assertLess(float(filtered[2, 0]), 1.0)
        self.assertLess(float(np.max(np.diff(filtered[:, 0]))), 1.0)

    def test_bounded_dynamics_enforces_step_and_acceleration(self):
        tokens = np.zeros((6, 64), dtype=np.float32)
        tokens[1::2] = 1.0
        filtered = MODULE.bounded_dynamics(tokens, self.executed() | {
            "source": np.asarray(["policy"] * 6),
            "monotonic_time_ns": np.arange(6, dtype=np.int64) * 20_000_000,
        }, 0.2, 0.1)
        step = MODULE.rms_rows(np.diff(filtered, axis=0))
        acceleration = MODULE.rms_rows(np.diff(filtered, n=2, axis=0))
        self.assertLessEqual(float(step.max()), 0.200001)
        self.assertLessEqual(float(acceleration.max()), 0.100001)


if __name__ == "__main__":
    unittest.main()
