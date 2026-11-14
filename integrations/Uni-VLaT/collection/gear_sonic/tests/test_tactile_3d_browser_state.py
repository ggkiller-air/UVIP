from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gear_sonic.scripts.replay_tactile_3d import (
    BrowserState,
    CatalogSelection,
    ExternalViewRuntime,
    close_external_view,
    external_frame_metadata,
    initial_selection,
    load_catalog,
    load_catalog_episode,
    map_external_command,
    parse_args,
    prepare_episode_runtime,
    publish_external_frame,
    require_complete_joint_mapping,
    validated_external_rgb,
)
from gear_sonic.tactile_3d.catalog import CONVERSION_VERSION, catalog_fingerprint
from gear_sonic.tactile_3d.episode import Episode


JOINT_NAMES = tuple(f"joint_{index:02d}" for index in range(43))


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tactile3DBrowserStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.catalog_path = self.root / "catalog.json"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _episode(
        episode_index: int,
        frames: int,
        npz: str,
        *,
        digest_char: str = "a",
        fps: float = 50.0,
    ) -> dict[str, object]:
        return {
            "episode_index": episode_index,
            "frames": frames,
            "fps": fps,
            "duration": frames / fps,
            "task": f"task-{episode_index}",
            "npz": npz,
            "source_sha256": digest_char * 64,
            "npz_sha256": digest_char * 64,
        }

    def _raw_catalog(self) -> dict[str, object]:
        raw = {
            "version": 1,
            "readonly": True,
            "source_digest": "",
            "cache_root": "cache",
            "datasets": [
                {
                    "name": "desk",
                    "task": "sweep",
                    "total_frames": 5,
                    "joint_names_sha256": _canonical_sha256(list(JOINT_NAMES)),
                    "episodes": [
                        self._episode(7, 3, "desk-7.npz", digest_char="b"),
                        self._episode(2, 2, "desk-2.npz", digest_char="a"),
                    ],
                },
                {
                    "name": "basket",
                    "task": "hold",
                    "total_frames": 4,
                    "joint_names_sha256": _canonical_sha256(list(JOINT_NAMES)),
                    "episodes": [
                        self._episode(5, 4, "basket-5.npz", digest_char="c")
                    ],
                },
            ],
        }
        raw["source_digest"] = catalog_fingerprint(raw["datasets"])
        return raw

    def _write_catalog(
        self,
        raw: dict[str, object] | None = None,
        *,
        seal: bool = True,
    ):
        raw = self._raw_catalog() if raw is None else raw
        if seal:
            raw["source_digest"] = catalog_fingerprint(raw["datasets"])
        self.catalog_path.write_text(
            json.dumps(raw), encoding="utf-8"
        )
        return load_catalog(self.catalog_path)

    def test_catalog_parses_readonly_schema_and_resolves_cache_paths(self) -> None:
        catalog = self._write_catalog()
        self.assertEqual(
            catalog.source_digest,
            catalog_fingerprint(self._raw_catalog()["datasets"]),
        )
        self.assertEqual(catalog.cache_root, self.cache.resolve())
        self.assertEqual([dataset.name for dataset in catalog.datasets], ["desk", "basket"])
        self.assertEqual(
            [episode.episode_index for episode in catalog.datasets[0].episodes], [2, 7]
        )
        self.assertEqual(
            catalog.datasets[0].episodes[0].npz,
            (self.cache / "desk-2.npz").resolve(),
        )
        self.assertEqual(
            catalog.datasets[0].joint_names_sha256,
            _canonical_sha256(list(JOINT_NAMES)),
        )

    def test_catalog_rejects_mutable_invalid_or_escaping_entries(self) -> None:
        cases: list[tuple[str, object, str, bool]] = [
            ("readonly", False, "readonly=true", True),
            ("source_digest", "bad", "source_digest", False),
            ("source_digest", "0" * 64, "does not match", False),
        ]
        for field, value, message, seal in cases:
            with self.subTest(field=field):
                raw = self._raw_catalog()
                raw[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self._write_catalog(raw, seal=seal)

        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][0]["npz"] = str(self.root / "outside.npz")
        with self.assertRaisesRegex(ValueError, "escapes cache_root"):
            self._write_catalog(raw)

        raw = self._raw_catalog()
        raw["datasets"][0]["total_frames"] = 999
        with self.assertRaisesRegex(ValueError, "total_frames"):
            self._write_catalog(raw)

    def test_initial_selection_uses_names_and_real_episode_indices(self) -> None:
        catalog = self._write_catalog()
        self.assertEqual(initial_selection(catalog), CatalogSelection(0, 0))
        self.assertEqual(
            initial_selection(catalog, "desk", 7), CatalogSelection(0, 1)
        )
        self.assertEqual(
            initial_selection(catalog, "basket", 5), CatalogSelection(1, 0)
        )
        with self.assertRaisesRegex(ValueError, "dataset not found"):
            initial_selection(catalog, "missing")
        with self.assertRaisesRegex(ValueError, "episode 99"):
            initial_selection(catalog, "desk", 99)

    def test_navigation_is_bounded_and_failed_load_keeps_active_item(self) -> None:
        state = BrowserState(self._write_catalog(), CatalogSelection(0, 0))
        self.assertFalse(state.request_episode(-1))
        self.assertTrue(state.request_episode(1))
        self.assertEqual(state.active, CatalogSelection(0, 0))
        self.assertEqual(state.pending, CatalogSelection(0, 1))
        self.assertFalse(state.request_dataset(1))
        state.fail_pending("broken cache")
        self.assertEqual(state.active, CatalogSelection(0, 0))
        self.assertIsNone(state.pending)
        self.assertIn("broken cache", state.status)

        self.assertTrue(state.request_episode(1, autoplay=True))
        self.assertTrue(state.commit_pending())
        self.assertEqual(state.active, CatalogSelection(0, 1))
        self.assertFalse(state.request_episode(1))

        self.assertTrue(state.request_dataset(1))
        self.assertEqual(state.pending, CatalogSelection(1, 0))
        self.assertFalse(state.commit_pending())
        self.assertEqual(state.active, CatalogSelection(1, 0))
        self.assertFalse(state.request_episode(1))

        self.assertTrue(state.request_dataset(-1))
        state.commit_pending()
        self.assertEqual(state.active, CatalogSelection(0, 0))

    def test_external_view_implies_headless_and_validates_rate(self) -> None:
        args = parse_args(
            [
                "episode.npz",
                "--robot-usd",
                "robot.usd",
                "--external-view-dir",
                str(self.root / "external"),
            ]
        )
        self.assertTrue(args.headless)
        self.assertEqual(args.external_view_fps, 25.0)

        args = parse_args(
            [
                "episode.npz",
                "--robot-usd",
                "robot.usd",
                "--external-view-dir",
                str(self.root / "external"),
                "--external-view-fps",
                "12.5",
            ]
        )
        self.assertEqual(args.external_view_fps, 12.5)

        for value in ("0", "nan", "inf"):
            with (
                self.subTest(value=value),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                parse_args(
                    [
                        "episode.npz",
                        "--robot-usd",
                        "robot.usd",
                        "--external-view-fps",
                        value,
                    ]
                )

    def test_external_commands_map_to_existing_replay_queue(self) -> None:
        expected = {
            ("play_pause", None): ("play_pause", None),
            ("restart", None): ("restart", None),
            ("quit", None): ("quit", None),
            ("frame", -1): ("frame", -1),
            ("frame", 1): ("frame", 1),
            ("episode", -1): ("episode", -1),
            ("dataset", 1): ("dataset", 1),
            ("seek", 17): ("seek", 17),
        }
        for incoming, mapped in expected.items():
            with self.subTest(incoming=incoming):
                self.assertEqual(map_external_command(*incoming), mapped)

        invalid = (
            ("unknown", None),
            ("play_pause", 1),
            ("frame", 0),
            ("dataset", True),
            ("seek", 1.5),
            ("seek", -1),
        )
        for incoming in invalid:
            with self.subTest(incoming=incoming), self.assertRaises(ValueError):
                map_external_command(*incoming)

    def test_external_metadata_and_rgb_validation_are_pure(self) -> None:
        identity = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)
        )
        tactile = np.zeros((2, 256), dtype=np.uint8)
        episode = Episode(
            state=np.zeros((2, 43), dtype=np.float32),
            root_orientation=identity,
            init_base_quat=identity[0],
            vest=tactile,
            left_arm=tactile,
            right_arm=tactile,
            joint_names=JOINT_NAMES,
            fps=50.0,
            timestamps=np.asarray([0.0, 0.02], dtype=np.float64),
        )

        class FakeRobot:
            dof_names = JOINT_NAMES[:2]

        runtime = prepare_episode_runtime(episode, FakeRobot(), "fixed")
        browser = BrowserState(self._write_catalog(), CatalogSelection(0, 0))
        metadata = external_frame_metadata(
            runtime,
            1,
            playing=False,
            browser=browser,
        )
        self.assertEqual(
            metadata,
            {
                "dataset": "desk",
                "episode": 2,
                "task": "task-2",
                "frame": 1,
                "frame_count": 2,
                "time": 0.02,
                "duration": 0.04,
                "playing": False,
                "status": "Ready",
                "source_digest": browser.catalog.source_digest,
            },
        )

        non_contiguous = np.zeros((2, 3, 4), dtype=np.uint8)[:, ::-1]
        validated = validated_external_rgb(non_contiguous)
        self.assertTrue(validated.flags.c_contiguous)
        self.assertEqual(validated.shape, (2, 3, 4))
        for invalid in (
            None,
            np.empty((0, 3, 4), dtype=np.uint8),
            np.zeros((2, 3, 4), dtype=np.float32),
        ):
            with self.subTest(type=type(invalid)), self.assertRaises(RuntimeError):
                validated_external_rgb(invalid)

    def test_external_publish_and_cleanup_order(self) -> None:
        identity = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        tactile = np.zeros((1, 256), dtype=np.uint8)
        episode = Episode(
            state=np.zeros((1, 1), dtype=np.float32),
            root_orientation=identity,
            init_base_quat=identity[0],
            vest=tactile,
            left_arm=tactile,
            right_arm=tactile,
            joint_names=("hip",),
            fps=50.0,
            timestamps=np.asarray([0.0], dtype=np.float64),
        )

        class Robot:
            dof_names = ("hip",)

        runtime = prepare_episode_runtime(episode, Robot(), "fixed")
        events: list[object] = []

        class Orchestrator:
            def step(self, **kwargs) -> None:
                events.append(("step", kwargs))

            def wait_until_complete(self) -> None:
                events.append("wait")

        class Rep:
            orchestrator = Orchestrator()

        class Annotator:
            def get_data(self) -> np.ndarray:
                events.append("get_data")
                return np.zeros((2, 3, 4), dtype=np.uint8)

            def detach(self, products) -> None:
                events.append(("detach", products))

        class Publisher:
            def publish(self, image, metadata) -> None:
                events.append(("publish", image.shape, metadata))

            def close(self) -> None:
                events.append("close")

        class RenderProduct:
            def destroy(self) -> None:
                events.append("destroy")

        render_product = RenderProduct()
        external = ExternalViewRuntime(
            rep=Rep(),
            publisher=Publisher(),
            render_product=render_product,
            annotator=Annotator(),
            period=0.04,
            next_publish=0.0,
        )
        publish_external_frame(
            external,
            runtime,
            0,
            playing=True,
            browser=None,
        )
        self.assertEqual(
            events[0],
            (
                "step",
                {
                    "rt_subframes": 1,
                    "delta_time": 0.0,
                    "pause_timeline": False,
                },
            ),
        )
        self.assertEqual(events[1], "get_data")
        self.assertEqual(events[2][0:2], ("publish", (2, 3, 4)))

        close_external_view(external)
        self.assertEqual(
            events[3:],
            [("detach", [render_product]), "destroy", "wait", "close"],
        )

    def test_catalog_episode_loader_checks_frame_and_fps_metadata(self) -> None:
        state = np.zeros((2, 43), dtype=np.float32)
        identity = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)
        )
        tactile = np.zeros((2, 256), dtype=np.uint8)
        episode_path = self.cache / "desk-2.npz"
        payload = {
            "state": state,
            "root_orientation": identity,
            "init_base_quat": identity[0],
            "vest": tactile,
            "left_arm": tactile,
            "right_arm": tactile,
            "joint_names": np.asarray(JOINT_NAMES, dtype=np.str_),
            "fps": np.asarray([50.0], dtype=np.float32),
            "timestamps": np.asarray([0.0, 0.02], dtype=np.float64),
            "episode_index": np.asarray([2], dtype=np.int64),
            "source_sha256": np.asarray("a" * 64, dtype=np.str_),
            "conversion_version": np.asarray(CONVERSION_VERSION, dtype=np.str_),
        }
        np.savez_compressed(episode_path, **payload)
        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(
            episode_path
        )
        catalog = self._write_catalog(raw)
        real_np_load = np.load
        with (
            mock.patch.object(
                Episode,
                "load",
                side_effect=AssertionError("catalog loading must not reopen the NPZ"),
            ),
            mock.patch(
                "gear_sonic.scripts.replay_tactile_3d.np.load",
                wraps=real_np_load,
            ) as load_npz,
        ):
            episode = load_catalog_episode(catalog, CatalogSelection(0, 0))
        self.assertEqual(load_npz.call_count, 1)
        self.assertEqual(episode.frame_count, 2)
        self.assertEqual(episode.joint_names, JOINT_NAMES)

        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(
            episode_path
        )
        raw["datasets"][0]["episodes"][1]["frames"] = 1
        raw["datasets"][0]["episodes"][1]["duration"] = 0.02
        raw["datasets"][0]["total_frames"] = 4
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "cached state"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(
            episode_path
        )
        raw["datasets"][0]["episodes"][1]["source_sha256"] = "d" * 64
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "source digest mismatch"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

        missing_tactile = {
            name: value for name, value in payload.items() if name != "left_arm"
        }
        np.savez_compressed(episode_path, **missing_tactile)
        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(
            episode_path
        )
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "missing required arrays: left_arm"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

        wrong_conversion = dict(payload)
        wrong_conversion["conversion_version"] = np.asarray("old", dtype=np.str_)
        np.savez_compressed(episode_path, **wrong_conversion)
        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(
            episode_path
        )
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "conversion version mismatch"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

        np.savez_compressed(episode_path, **payload)
        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = "e" * 64
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "file digest mismatch"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

        actual_path = self.cache / "actual-desk-2.npz"
        episode_path.replace(actual_path)
        episode_path.symlink_to(actual_path.name)
        raw = self._raw_catalog()
        raw["datasets"][0]["episodes"][1]["npz_sha256"] = _file_sha256(actual_path)
        catalog = self._write_catalog(raw)
        with self.assertRaisesRegex(ValueError, "cannot safely open"):
            load_catalog_episode(catalog, CatalogSelection(0, 0))

    def test_catalog_fingerprint_binds_runtime_fields(self) -> None:
        raw = self._raw_catalog()
        raw["datasets"][0]["task"] = "tampered task"
        with self.assertRaisesRegex(ValueError, "source_digest does not match"):
            self._write_catalog(raw, seal=False)

    def test_catalog_smoke_mapping_requires_every_fake_robot_joint(self) -> None:
        identity = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        tactile = np.zeros((1, 256), dtype=np.uint8)
        episode = Episode(
            state=np.zeros((1, 2), dtype=np.float32),
            root_orientation=identity,
            init_base_quat=identity[0],
            vest=tactile,
            left_arm=tactile,
            right_arm=tactile,
            joint_names=("hip", "knee"),
            fps=50.0,
            timestamps=np.asarray([0.0], dtype=np.float64),
        )

        class FakeRobot:
            def __init__(
                self,
                dof_names: tuple[str, ...],
                num_dof: int | None = None,
            ) -> None:
                self.dof_names = dof_names
                self.num_dof = len(dof_names) if num_dof is None else num_dof

        complete = FakeRobot(("hip", "knee"))
        runtime = prepare_episode_runtime(episode, complete, "fixed")
        self.assertEqual(require_complete_joint_mapping(runtime, complete), 2)

        incomplete = FakeRobot(("hip", "ankle"))
        runtime = prepare_episode_runtime(episode, incomplete, "fixed")
        with self.assertRaisesRegex(ValueError, "missing robot joints.*ankle"):
            require_complete_joint_mapping(runtime, incomplete)

        inconsistent = FakeRobot(("hip", "knee"), num_dof=3)
        runtime = prepare_episode_runtime(episode, inconsistent, "fixed")
        with self.assertRaisesRegex(ValueError, "dof_names length.*num_dof"):
            require_complete_joint_mapping(runtime, inconsistent)


if __name__ == "__main__":
    unittest.main()
