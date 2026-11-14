from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from gear_sonic.tactile_3d.catalog import (
    CATALOG_VERSION,
    CatalogError,
    catalog_fingerprint,
    prepare_catalog,
)
from gear_sonic.tactile_3d.episode import Episode


TASK = "Test the strict tactile replay catalog."
JOINT_NAMES = [f"joint_{index:02d}" for index in range(43)]
TACTILE_NAMES = [f"raw_{index:03d}" for index in range(1, 257)]


def _jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def _frame(episode_index: int, frames: int, global_offset: int) -> pd.DataFrame:
    frame_index = np.arange(frames, dtype=np.int64)
    return pd.DataFrame(
        {
            "observation.state": [
                np.full(43, episode_index + index / 100.0, dtype=np.float64)
                for index in frame_index
            ],
            "action.wbc": [np.full(43, index, dtype=np.float64) for index in frame_index],
            "observation.root_orientation": [
                np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64) for _ in frame_index
            ],
            "observation.init_base_quat": [
                np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64) for _ in frame_index
            ],
            "observation.tactile_vest": [
                np.full(256, index, dtype=np.uint8) for index in frame_index
            ],
            "observation.tactile_left_arm": [
                np.full(256, index + 1, dtype=np.uint8) for index in frame_index
            ],
            "observation.tactile_right_arm": [
                np.full(256, index + 2, dtype=np.uint8) for index in frame_index
            ],
            "timestamp": frame_index.astype(np.float64) / 50.0,
            "frame_index": frame_index,
            "episode_index": np.full(frames, episode_index, dtype=np.int64),
            "index": global_offset + frame_index,
            "task_index": np.zeros(frames, dtype=np.int64),
        }
    )


def _make_dataset(root: Path, name: str = "sample_merged_clean") -> Path:
    dataset = root / name
    (dataset / "meta").mkdir(parents=True)
    (dataset / "data/chunk-000").mkdir(parents=True)
    lengths = [3, 2]
    features = {
        "observation.state": {
            "dtype": "float64",
            "shape": [43],
            "names": JOINT_NAMES,
        },
        "action.wbc": {"dtype": "float64", "shape": [43], "names": JOINT_NAMES},
        "observation.root_orientation": {
            "dtype": "float64",
            "shape": [4],
            "names": ["base_qw", "base_qx", "base_qy", "base_qz"],
        },
        "observation.init_base_quat": {
            "dtype": "float64",
            "shape": [4],
            "names": ["init_qw", "init_qx", "init_qy", "init_qz"],
        },
    }
    for column in (
        "observation.tactile_vest",
        "observation.tactile_left_arm",
        "observation.tactile_right_arm",
    ):
        features[column] = {"dtype": "uint8", "shape": [256], "names": TACTILE_NAMES}
    info = {
        "codebase_version": "v2.1",
        "total_episodes": len(lengths),
        "total_frames": sum(lengths),
        "total_tasks": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 50,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": features,
    }
    (dataset / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    _jsonl(dataset / "meta/tasks.jsonl", [{"task_index": 0, "task": TASK}])
    _jsonl(
        dataset / "meta/episodes.jsonl",
        [
            {"episode_index": index, "tasks": [TASK], "length": frames}
            for index, frames in enumerate(lengths)
        ],
    )
    offset = 0
    for episode_index, frames in enumerate(lengths):
        _frame(episode_index, frames, offset).to_parquet(
            dataset / f"data/chunk-000/episode_{episode_index:06d}.parquet", index=False
        )
        offset += frames
    return dataset


def _rewrite_parquet(path: Path, mutate) -> None:
    frame = pd.read_parquet(path)
    mutate(frame)
    frame.to_parquet(path, index=False)


class Tactile3dCatalogTests(unittest.TestCase):
    def test_prepares_fixed_runtime_schema_without_source_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dataset = _make_dataset(base / "sources")
            cache = base / "cache"
            catalog_path = base / "runtime/catalog.json"

            catalog = prepare_catalog([dataset.parent], cache, catalog_path)

            self.assertEqual(
                list(catalog),
                ["version", "readonly", "source_digest", "cache_root", "datasets"],
            )
            self.assertEqual(catalog["version"], CATALOG_VERSION)
            self.assertIs(catalog["readonly"], True)
            self.assertRegex(catalog["source_digest"], r"^[0-9a-f]{64}$")
            self.assertEqual(catalog["cache_root"], cache.resolve().as_posix())
            self.assertEqual(len(catalog["datasets"]), 1)
            dataset_entry = catalog["datasets"][0]
            self.assertEqual(
                list(dataset_entry),
                ["name", "task", "total_frames", "joint_names_sha256", "episodes"],
            )
            self.assertEqual(dataset_entry["name"], "sample_merged_clean")
            self.assertEqual(dataset_entry["task"], TASK)
            self.assertEqual(dataset_entry["total_frames"], 5)
            expected_joint_names_sha256 = hashlib.sha256(
                json.dumps(
                    JOINT_NAMES,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            self.assertEqual(
                dataset_entry["joint_names_sha256"], expected_joint_names_sha256
            )
            self.assertEqual(len(dataset_entry["episodes"]), 2)
            self.assertEqual(
                list(dataset_entry["episodes"][0]),
                [
                    "episode_index",
                    "frames",
                    "fps",
                    "duration",
                    "task",
                    "npz",
                    "source_sha256",
                    "npz_sha256",
                ],
            )
            self.assertNotIn(dataset.resolve().as_posix(), json.dumps(catalog))
            self.assertFalse(Path(dataset_entry["episodes"][0]["npz"]).is_absolute())
            self.assertEqual(json.loads(catalog_path.read_text(encoding="utf-8")), catalog)

            episode_entry = dataset_entry["episodes"][0]
            source = dataset / "data/chunk-000/episode_000000.parquet"
            self.assertEqual(
                episode_entry["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            cached = cache / episode_entry["npz"]
            self.assertEqual(
                episode_entry["npz_sha256"], hashlib.sha256(cached.read_bytes()).hexdigest()
            )
            self.assertEqual(
                catalog["source_digest"], catalog_fingerprint(catalog["datasets"])
            )
            changed_identity = json.loads(json.dumps(catalog["datasets"]))
            changed_identity[0]["joint_names_sha256"] = "0" * 64
            self.assertNotEqual(
                catalog["source_digest"], catalog_fingerprint(changed_identity)
            )
            changed_identity = json.loads(json.dumps(catalog["datasets"]))
            changed_identity[0]["episodes"][0]["npz_sha256"] = "0" * 64
            self.assertNotEqual(
                catalog["source_digest"], catalog_fingerprint(changed_identity)
            )
            loaded = Episode.load(cached)
            self.assertEqual(loaded.frame_count, 3)
            self.assertEqual(loaded.state.shape, (3, 43))
            self.assertEqual(loaded.vest.shape, (3, 256))
            self.assertEqual(loaded.fps, 50.0)

            previous_mtime = cached.stat().st_mtime_ns
            repeated = prepare_catalog([dataset], cache, catalog_path)
            self.assertEqual(repeated, catalog)
            self.assertEqual(cached.stat().st_mtime_ns, previous_mtime)

            with np.load(cached, allow_pickle=False) as stored:
                corrupted = {name: np.asarray(stored[name]) for name in stored.files}
            corrupted["state"] = corrupted["state"] + 100.0
            np.savez_compressed(cached, **corrupted)
            repaired = prepare_catalog([dataset], cache, catalog_path)
            self.assertEqual(repaired, catalog)
            self.assertLess(float(Episode.load(cached).state[0, 0]), 1.0)

    def test_joint_name_change_gets_new_identity_without_overwriting_old_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dataset = _make_dataset(base / "sources")
            cache = base / "cache"
            old_catalog_path = base / "runtime/catalog-old.json"
            new_catalog_path = base / "runtime/catalog-new.json"

            old_catalog = prepare_catalog([dataset], cache, old_catalog_path)
            old_catalog_bytes = old_catalog_path.read_bytes()
            old_dataset = old_catalog["datasets"][0]
            old_episode = old_dataset["episodes"][0]
            old_cache = cache / old_episode["npz"]
            old_cache_bytes = old_cache.read_bytes()

            info_path = dataset / "meta/info.json"
            info = json.loads(info_path.read_text(encoding="utf-8"))
            changed_joint_names = list(JOINT_NAMES)
            changed_joint_names[0] = "renamed_joint_00"
            info["features"]["observation.state"]["names"] = changed_joint_names
            info["features"]["action.wbc"]["names"] = changed_joint_names
            info_path.write_text(json.dumps(info), encoding="utf-8")

            new_catalog = prepare_catalog([dataset], cache, new_catalog_path)
            new_dataset = new_catalog["datasets"][0]
            new_episode = new_dataset["episodes"][0]
            new_cache = cache / new_episode["npz"]

            self.assertEqual(old_catalog_path.read_bytes(), old_catalog_bytes)
            self.assertNotEqual(new_catalog["source_digest"], old_catalog["source_digest"])
            self.assertNotEqual(
                new_dataset["joint_names_sha256"], old_dataset["joint_names_sha256"]
            )
            self.assertEqual(new_episode["source_sha256"], old_episode["source_sha256"])
            self.assertNotEqual(new_episode["npz"], old_episode["npz"])
            self.assertTrue(old_cache.is_file())
            self.assertTrue(new_cache.is_file())
            self.assertEqual(old_cache.read_bytes(), old_cache_bytes)
            self.assertEqual(
                old_episode["npz_sha256"], hashlib.sha256(old_cache_bytes).hexdigest()
            )
            self.assertEqual(
                new_episode["npz_sha256"], hashlib.sha256(new_cache.read_bytes()).hexdigest()
            )
            with np.load(old_cache, allow_pickle=False) as old_npz:
                self.assertEqual(str(old_npz["joint_names"][0]), JOINT_NAMES[0])
            with np.load(new_cache, allow_pickle=False) as new_npz:
                self.assertEqual(str(new_npz["joint_names"][0]), changed_joint_names[0])

    def test_rejects_missing_or_wrong_width_tactile_in_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            missing = _make_dataset(base / "missing", "missing_merged_clean")
            missing_parquet = missing / "data/chunk-000/episode_000000.parquet"
            _rewrite_parquet(
                missing_parquet,
                lambda frame: frame.drop(columns=["observation.tactile_left_arm"], inplace=True),
            )
            with self.assertRaisesRegex(CatalogError, "tactile_left_arm"):
                prepare_catalog([missing], base / "cache-a", base / "catalog-a.json")

            wrong = _make_dataset(base / "wrong", "wrong_merged_clean")
            wrong_parquet = wrong / "data/chunk-000/episode_000000.parquet"
            _rewrite_parquet(
                wrong_parquet,
                lambda frame: frame.__setitem__(
                    "observation.tactile_right_arm",
                    [np.zeros(255, dtype=np.uint8) for _ in range(len(frame))],
                ),
            )
            with self.assertRaisesRegex(CatalogError, "tactile_right_arm.*shape"):
                prepare_catalog([wrong], base / "cache-b", base / "catalog-b.json")

    def test_rejects_row_count_and_index_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            rows = _make_dataset(base / "rows", "rows_merged_clean")
            episodes_path = rows / "meta/episodes.jsonl"
            records = [json.loads(line) for line in episodes_path.read_text().splitlines()]
            records[0]["length"] = 4
            _jsonl(episodes_path, records)
            info_path = rows / "meta/info.json"
            info = json.loads(info_path.read_text())
            info["total_frames"] = 6
            info_path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "metadata says 4 frames, parquet has 3"):
                prepare_catalog([rows], base / "cache-a", base / "catalog-a.json")

            indices = _make_dataset(base / "indices", "indices_merged_clean")
            parquet = indices / "data/chunk-000/episode_000001.parquet"
            _rewrite_parquet(parquet, lambda frame: frame.__setitem__("frame_index", [1, 2]))
            with self.assertRaisesRegex(CatalogError, "frame_index must be contiguous"):
                prepare_catalog([indices], base / "cache-b", base / "catalog-b.json")

    def test_rejects_path_escape_and_outputs_inside_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            escaped = _make_dataset(base / "escaped", "escaped_merged_clean")
            info_path = escaped / "meta/info.json"
            info = json.loads(info_path.read_text())
            info["data_path"] = "../episode_{episode_index:06d}.parquet"
            info_path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "escapes dataset"):
                prepare_catalog([escaped], base / "cache-a", base / "catalog-a.json")

            dataset = _make_dataset(base / "source", "source_merged_clean")
            inside_cache = dataset / "cache"
            with self.assertRaisesRegex(CatalogError, "cache root must not be inside"):
                prepare_catalog([dataset], inside_cache, base / "catalog-b.json")
            self.assertFalse(inside_cache.exists())
            inside_catalog = dataset / "catalog.json"
            with self.assertRaisesRegex(CatalogError, "catalog output must not be inside"):
                prepare_catalog([dataset], base / "cache-c", inside_catalog)
            self.assertFalse(inside_catalog.exists())

    def test_rejects_meta_dimension_mismatch_and_extra_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dimensions = _make_dataset(base / "dimensions", "dimensions_merged_clean")
            info_path = dimensions / "meta/info.json"
            info = json.loads(info_path.read_text())
            info["features"]["observation.tactile_vest"]["shape"] = [255]
            info_path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "tactile_vest.*shape"):
                prepare_catalog([dimensions], base / "cache-a", base / "catalog-a.json")

            extra = _make_dataset(base / "extra", "extra_merged_clean")
            _frame(2, 1, 5).to_parquet(
                extra / "data/chunk-000/episode_000002.parquet", index=False
            )
            with self.assertRaisesRegex(CatalogError, "parquet set does not match episodes"):
                prepare_catalog([extra], base / "cache-b", base / "catalog-b.json")


if __name__ == "__main__":
    unittest.main()
