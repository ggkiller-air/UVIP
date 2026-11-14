from pathlib import Path
import tempfile
import unittest

import numpy as np

from gear_sonic.utils.inference.deployment_trace import (
    DeploymentTraceRecorder,
    snapshot_tree,
)
from gear_sonic.scripts.inspect_deployment_trace import (
    feedback_timestamps,
    policy_source_mask,
    step_metrics,
)


class DeploymentTraceRecorderTest(unittest.TestCase):
    def test_records_exact_observation_chunk_and_executed_sequence(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            recorder = DeploymentTraceRecorder(
                run_dir,
                manifest={"label": "basket-loading-ours", "use_tactile": True},
                execution_batch_size=2,
            )

            observation = {
                "video": {
                    "ego_view_left": np.arange(24, dtype=np.uint8).reshape(1, 1, 2, 4, 3),
                    "ego_view_right": np.full((1, 1, 2, 4, 3), 17, dtype=np.uint8),
                },
                "q": np.arange(43, dtype=np.float32).reshape(1, 1, 43),
                "state": {"projected_gravity": np.array([[[0.0, 0.0, -1.0]]])},
                "tactile": {"vest": np.arange(256, dtype=np.uint8).reshape(1, 1, 256)},
                "language": {"annotation.human.task_description": [["hold basket"]]},
            }
            obs_arrays, obs_metadata = snapshot_tree(observation, prefix="observation")
            action = {
                "action.motion_token": np.arange(40 * 64, dtype=np.float32).reshape(1, 40, 64),
                "action.left_hand_joints": np.zeros((1, 40, 7), dtype=np.float32),
                "action.right_hand_joints": np.ones((1, 40, 7), dtype=np.float32),
            }
            recorder.record_inference(
                inference_id=3,
                observation_arrays=obs_arrays,
                observation_metadata=obs_metadata,
                action=action,
                info={"server": "ok"},
                metadata={"inference_latency_sec": 0.25, "accepted_for_control": True},
            )
            recorder.record_event("keyboard", {"key": "p"})

            for index in range(3):
                recorder.record_executed_action(
                    protocol_frame_index=100 + index,
                    inference_id=3,
                    chunk_index=7 + index,
                    source="policy",
                    motion_token=np.full(64, index, dtype=np.float32),
                    left_hand_joints=np.zeros(7, dtype=np.float32),
                    right_hand_joints=np.ones(7, dtype=np.float32),
                    qpos=np.arange(43, dtype=np.float32) + index,
                    qpos_target=np.arange(43, dtype=np.float32) + index + 0.25,
                    wbc_action=np.arange(43, dtype=np.float32) + index + 0.5,
                    body_dq=np.arange(29, dtype=np.float32) + index,
                    qpos_state_timestamp=123.0 + index,
                    feedback_index=200 + index,
                    feedback_sample_monotonic_ns=300 + index,
                )
            recorder.close()

            self.assertTrue((run_dir / "COMPLETE.json").is_file())
            self.assertIn('"key": "p"', (run_dir / "events.jsonl").read_text())
            inference_path = run_dir / "inference" / "inference_000003.npz"
            with np.load(inference_path, allow_pickle=False) as payload:
                paths = str(payload["__metadata_json__"])
                self.assertIn("observation/video/ego_view_left", paths)
                self.assertIn("action/action.motion_token", paths)
                matching = [
                    key
                    for key in payload.files
                    if key != "__metadata_json__"
                    and payload[key].shape == (1, 40, 64)
                ]
                self.assertEqual(len(matching), 1)
                np.testing.assert_array_equal(payload[matching[0]], action["action.motion_token"])

            parts = sorted((run_dir / "executed").glob("part_*.npz"))
            self.assertEqual(len(parts), 2)
            with np.load(parts[0], allow_pickle=False) as payload:
                np.testing.assert_array_equal(payload["protocol_frame_index"], [100, 101])
                np.testing.assert_array_equal(payload["chunk_index"], [7, 8])
                self.assertEqual(payload["motion_token"].shape, (2, 64))
                self.assertEqual(payload["qpos"].shape, (2, 43))
                self.assertEqual(payload["qpos_target"].shape, (2, 43))
                self.assertEqual(payload["wbc_action"].shape, (2, 43))
                self.assertEqual(payload["body_dq"].shape, (2, 29))
                np.testing.assert_array_equal(payload["feedback_index"], [200, 201])
                self.assertTrue(payload["qpos_valid"].all())

    def test_refuses_existing_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                DeploymentTraceRecorder(temporary, manifest={})

    def test_step_metrics_separates_chunk_boundaries(self):
        values = np.asarray([[0.0], [1.0], [2.0], [12.0], [13.0]])
        stats = step_metrics(values, np.asarray([False, False, True, False]))
        self.assertEqual(stats["within_chunk"]["count"], 3)
        self.assertEqual(stats["within_chunk"]["max"], 1.0)
        self.assertEqual(stats["chunk_boundary"]["count"], 1)
        self.assertEqual(stats["chunk_boundary"]["max"], 10.0)

    def test_feedback_timestamps_fall_back_when_state_clock_is_constant(self):
        timestamp, source = feedback_timestamps(
            np.asarray([123.0, 123.0, 123.0]),
            np.asarray([1_000_000_000, 1_020_000_000, 1_040_000_000]),
        )
        np.testing.assert_allclose(timestamp, [1.0, 1.02, 1.04])
        self.assertEqual(source, "sample_monotonic")

    def test_feedback_timestamps_prefer_advancing_state_clock(self):
        timestamp, source = feedback_timestamps(
            np.asarray([10.0, 10.02, 10.04]),
            np.asarray([1_000_000_000, 1_030_000_000, 1_060_000_000]),
        )
        np.testing.assert_allclose(timestamp, [10.0, 10.02, 10.04])
        self.assertEqual(source, "state_timestamp")

    def test_policy_source_mask_includes_chunk_blends_only(self):
        mask = policy_source_mask(
            np.asarray(
                ["initial_pose", "policy", "policy_chunk_blend", "initial_pose_ramp"]
            )
        )
        np.testing.assert_array_equal(mask, [False, True, True, False])


if __name__ == "__main__":
    unittest.main()
