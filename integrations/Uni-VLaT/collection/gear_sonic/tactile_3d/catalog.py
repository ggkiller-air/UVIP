"""Strict, read-only preparation of merged LeRobot datasets for tactile replay."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from string import Formatter
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


CATALOG_VERSION = 1
CONVERSION_VERSION = "tactile-3d-npz-v2"
DATASET_PATTERN = "merged_clean"
JOINT_COUNT = 43
TACTILE_WIDTH = 256

STATE_COLUMN = "observation.state"
ACTION_COLUMN = "action.wbc"
ROOT_COLUMN = "observation.root_orientation"
INIT_BASE_COLUMN = "observation.init_base_quat"
TACTILE_COLUMNS = {
    "vest": "observation.tactile_vest",
    "left_arm": "observation.tactile_left_arm",
    "right_arm": "observation.tactile_right_arm",
}
INDEX_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
PARQUET_COLUMNS = (
    STATE_COLUMN,
    ACTION_COLUMN,
    ROOT_COLUMN,
    INIT_BASE_COLUMN,
    *TACTILE_COLUMNS.values(),
    *INDEX_COLUMNS,
)


class CatalogError(ValueError):
    """Raised when source data cannot be represented without guessing or repair."""


@dataclass(frozen=True)
class _EpisodeSpec:
    episode_index: int
    frames: int
    task: str
    task_index: int
    parquet: Path


@dataclass(frozen=True)
class _DatasetSpec:
    path: Path
    name: str
    task: str
    fps: float
    total_frames: int
    joint_names: tuple[str, ...]
    episodes: tuple[_EpisodeSpec, ...]


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _resolved_directory(path: str | Path, label: str) -> Path:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as exc:
        raise CatalogError(f"{label} does not exist: {candidate}") from exc
    if not resolved.is_dir():
        raise CatalogError(f"{label} is not a directory: {resolved}")
    return resolved


def discover_datasets(dataset_roots: Sequence[str | Path]) -> tuple[Path, ...]:
    """Find ``*merged_clean`` directories below explicit roots without following links."""
    if not dataset_roots:
        raise CatalogError("at least one dataset root is required")

    discovered: set[Path] = set()
    for root_arg in dataset_roots:
        root = _resolved_directory(root_arg, "dataset root")
        if root.name.endswith(DATASET_PATTERN):
            discovered.add(root)
            continue

        for directory, child_names, _ in os.walk(root, followlinks=False):
            current = Path(directory)
            matches = [name for name in child_names if name.endswith(DATASET_PATTERN)]
            for name in matches:
                child = current / name
                try:
                    resolved = child.resolve(strict=True)
                except (FileNotFoundError, RuntimeError) as exc:
                    raise CatalogError(f"dataset candidate cannot be resolved: {child}") from exc
                if not _is_within(resolved, root):
                    raise CatalogError(f"dataset candidate escapes its root: {child} -> {resolved}")
                if not resolved.is_dir():
                    raise CatalogError(f"dataset candidate is not a directory: {resolved}")
                discovered.add(resolved)
                child_names.remove(name)
            child_names[:] = [name for name in child_names if not (current / name).is_symlink()]

    if not discovered:
        raise CatalogError("no *merged_clean dataset directories found under the supplied roots")

    by_name: dict[str, Path] = {}
    for path in sorted(discovered):
        previous = by_name.get(path.name)
        if previous is not None and previous != path:
            raise CatalogError(
                f"duplicate dataset name {path.name!r}: {previous} and {path}"
            )
        by_name[path.name] = path
    return tuple(sorted(discovered, key=lambda item: (item.name, item.as_posix())))


def _source_file(dataset: Path, relative: str | PurePosixPath, label: str) -> Path:
    relative_path = PurePosixPath(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise CatalogError(f"{label} is not a safe relative path: {relative_path}")
    candidate = dataset.joinpath(*relative_path.parts)
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as exc:
        raise CatalogError(f"missing {label}: {candidate}") from exc
    if not _is_within(resolved, dataset):
        raise CatalogError(f"{label} escapes dataset: {candidate} -> {resolved}")
    if not resolved.is_file():
        raise CatalogError(f"{label} is not a regular file: {resolved}")
    return resolved


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"invalid {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CatalogError(f"{label} must contain a JSON object: {path}")
    return value


def _load_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise CatalogError(f"cannot read {label}: {path}: {exc}") from exc
    if not lines or any(not line.strip() for line in lines):
        raise CatalogError(f"{label} must be non-empty JSONL without blank records: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CatalogError(f"invalid {label} record {line_number}: {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise CatalogError(f"{label} record {line_number} is not an object: {path}")
        records.append(record)
    return records


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CatalogError(f"{label} must be an integer >= {minimum}, got {value!r}")
    return value


def _finite_positive(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise CatalogError(f"{label} must be a finite positive number, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CatalogError(f"{label} must be a finite positive number, got {value!r}") from exc
    if not math.isfinite(result) or result <= 0:
        raise CatalogError(f"{label} must be a finite positive number, got {value!r}")
    return result


def _feature(
    features: Mapping[str, Any],
    name: str,
    *,
    width: int,
    dtypes: set[str],
    names_required: bool,
) -> tuple[str, ...]:
    value = features.get(name)
    if not isinstance(value, dict):
        raise CatalogError(f"meta/info.json is missing feature {name!r}")
    if value.get("shape") != [width]:
        raise CatalogError(f"feature {name!r} must declare shape [{width}]")
    if value.get("dtype") not in dtypes:
        raise CatalogError(
            f"feature {name!r} must declare dtype in {sorted(dtypes)}, got {value.get('dtype')!r}"
        )
    names = value.get("names")
    if names_required:
        if (
            not isinstance(names, list)
            or len(names) != width
            or any(not isinstance(item, str) or not item for item in names)
            or len(set(names)) != width
        ):
            raise CatalogError(f"feature {name!r} must have {width} unique non-empty names")
        return tuple(names)
    if names is not None and (not isinstance(names, list) or len(names) != width):
        raise CatalogError(f"feature {name!r} names must be null or contain {width} entries")
    return tuple(names or ())


def _render_data_path(template: Any, episode_index: int, chunks_size: int) -> PurePosixPath:
    if not isinstance(template, str) or not template:
        raise CatalogError("meta/info.json data_path must be a non-empty string")
    allowed_fields = {"episode_chunk", "episode_index"}
    try:
        parsed = list(Formatter().parse(template))
    except ValueError as exc:
        raise CatalogError(f"invalid data_path template: {template!r}") from exc
    fields = {field for _, field, _, _ in parsed if field is not None}
    if not fields or not fields.issubset(allowed_fields):
        raise CatalogError(
            f"data_path template may only use episode_chunk and episode_index: {template!r}"
        )
    for _, field, _, conversion in parsed:
        if field is not None and ("." in field or "[" in field or conversion is not None):
            raise CatalogError(f"unsafe data_path template field: {template!r}")
    try:
        rendered = template.format(
            episode_chunk=episode_index // chunks_size,
            episode_index=episode_index,
        )
    except (KeyError, ValueError) as exc:
        raise CatalogError(f"invalid data_path template: {template!r}") from exc
    path = PurePosixPath(rendered)
    if path.is_absolute() or ".." in path.parts:
        raise CatalogError(f"data_path escapes dataset for episode {episode_index}: {rendered!r}")
    return path


def _parse_dataset(path: Path) -> _DatasetSpec:
    info_path = _source_file(path, "meta/info.json", "meta/info.json")
    tasks_path = _source_file(path, "meta/tasks.jsonl", "meta/tasks.jsonl")
    episodes_path = _source_file(path, "meta/episodes.jsonl", "meta/episodes.jsonl")
    info = _load_json_object(info_path, "meta/info.json")
    tasks = _load_jsonl(tasks_path, "meta/tasks.jsonl")
    episode_records = _load_jsonl(episodes_path, "meta/episodes.jsonl")

    if info.get("codebase_version") != "v2.1":
        raise CatalogError(
            f"{path.name}: expected LeRobot codebase_version 'v2.1', "
            f"got {info.get('codebase_version')!r}"
        )
    total_episodes = _integer(info.get("total_episodes"), "total_episodes", minimum=1)
    total_frames = _integer(info.get("total_frames"), "total_frames", minimum=1)
    total_tasks = _integer(info.get("total_tasks"), "total_tasks", minimum=1)
    chunks_size = _integer(info.get("chunks_size"), "chunks_size", minimum=1)
    fps = _finite_positive(info.get("fps"), "fps")

    if len(tasks) != total_tasks:
        raise CatalogError(
            f"{path.name}: total_tasks={total_tasks}, but tasks.jsonl has {len(tasks)} records"
        )
    task_by_index: dict[int, str] = {}
    for record in tasks:
        index = _integer(record.get("task_index"), "task_index")
        task = record.get("task")
        if not isinstance(task, str) or not task.strip():
            raise CatalogError(f"{path.name}: task {index} must be a non-empty string")
        if index in task_by_index:
            raise CatalogError(f"{path.name}: duplicate task_index {index}")
        task_by_index[index] = task
    if sorted(task_by_index) != list(range(total_tasks)):
        raise CatalogError(f"{path.name}: task indices must be contiguous from zero")
    if total_tasks != 1:
        raise CatalogError(f"{path.name}: replay catalog requires exactly one task per dataset")
    dataset_task = task_by_index[0]

    features = info.get("features")
    if not isinstance(features, dict):
        raise CatalogError(f"{path.name}: meta/info.json features must be an object")
    float_dtypes = {"float32", "float64"}
    joint_names = _feature(
        features,
        STATE_COLUMN,
        width=JOINT_COUNT,
        dtypes=float_dtypes,
        names_required=True,
    )
    action_names = _feature(
        features,
        ACTION_COLUMN,
        width=JOINT_COUNT,
        dtypes=float_dtypes,
        names_required=True,
    )
    if action_names != joint_names:
        raise CatalogError(f"{path.name}: action.wbc names must match observation.state names")
    _feature(
        features, ROOT_COLUMN, width=4, dtypes=float_dtypes, names_required=True
    )
    _feature(
        features, INIT_BASE_COLUMN, width=4, dtypes=float_dtypes, names_required=True
    )
    for column in TACTILE_COLUMNS.values():
        _feature(features, column, width=TACTILE_WIDTH, dtypes={"uint8"}, names_required=True)

    if len(episode_records) != total_episodes:
        raise CatalogError(
            f"{path.name}: total_episodes={total_episodes}, but episodes.jsonl has "
            f"{len(episode_records)} records"
        )
    by_index: dict[int, dict[str, Any]] = {}
    for record in episode_records:
        index = _integer(record.get("episode_index"), "episode_index")
        if index in by_index:
            raise CatalogError(f"{path.name}: duplicate episode_index {index}")
        by_index[index] = record
    if sorted(by_index) != list(range(total_episodes)):
        raise CatalogError(f"{path.name}: episode indices must be contiguous from zero")

    data_template = info.get("data_path")
    episode_specs: list[_EpisodeSpec] = []
    for episode_index in range(total_episodes):
        record = by_index[episode_index]
        frames = _integer(record.get("length"), f"episode {episode_index} length", minimum=1)
        episode_tasks = record.get("tasks")
        if episode_tasks != [dataset_task]:
            raise CatalogError(
                f"{path.name}: episode {episode_index} tasks must be exactly [{dataset_task!r}]"
            )
        relative = _render_data_path(data_template, episode_index, chunks_size)
        parquet = _source_file(path, relative, f"episode {episode_index} parquet")
        episode_specs.append(
            _EpisodeSpec(episode_index, frames, dataset_task, 0, parquet)
        )
    if sum(episode.frames for episode in episode_specs) != total_frames:
        raise CatalogError(f"{path.name}: episode lengths do not sum to total_frames")

    data_root = path / "data"
    try:
        resolved_data_root = data_root.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as exc:
        raise CatalogError(f"{path.name}: missing data directory") from exc
    if not _is_within(resolved_data_root, path) or not resolved_data_root.is_dir():
        raise CatalogError(f"{path.name}: data directory escapes dataset")
    actual_parquets: set[Path] = set()
    for parquet in resolved_data_root.rglob("*.parquet"):
        try:
            resolved = parquet.resolve(strict=True)
        except (FileNotFoundError, RuntimeError) as exc:
            raise CatalogError(f"{path.name}: parquet cannot be resolved: {parquet}") from exc
        if not _is_within(resolved, path):
            raise CatalogError(f"{path.name}: parquet escapes dataset: {parquet} -> {resolved}")
        if not resolved.is_file():
            raise CatalogError(f"{path.name}: parquet is not a regular file: {resolved}")
        actual_parquets.add(resolved)
    expected_parquets = {episode.parquet for episode in episode_specs}
    if actual_parquets != expected_parquets:
        missing = sorted(expected_parquets - actual_parquets)
        extra = sorted(actual_parquets - expected_parquets)
        raise CatalogError(
            f"{path.name}: parquet set does not match episodes; missing={missing}, extra={extra}"
        )

    return _DatasetSpec(
        path=path,
        name=path.name,
        task=dataset_task,
        fps=fps,
        total_frames=total_frames,
        joint_names=joint_names,
        episodes=tuple(episode_specs),
    )


def _stable_sha256(path: Path) -> tuple[str, tuple[int, int, int, int]]:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if identity_before != identity_after:
        raise CatalogError(f"source changed while hashing: {path}")
    return digest.hexdigest(), identity_after


def _stack_vector(frame: Any, column: str, rows: int, width: int) -> np.ndarray:
    if column not in frame.columns:
        raise CatalogError(f"parquet is missing required column {column!r}")
    try:
        result = np.stack(frame[column].to_numpy())
    except (TypeError, ValueError) as exc:
        raise CatalogError(f"column {column!r} cannot be stacked into [{rows}, {width}]") from exc
    if result.shape != (rows, width):
        raise CatalogError(
            f"column {column!r} must have shape [{rows}, {width}], got {result.shape}"
        )
    return result


def _numeric_vector(
    frame: Any, column: str, rows: int, width: int, *, integer: bool = False
) -> np.ndarray:
    result = _stack_vector(frame, column, rows, width)
    expected_kinds = "iu" if integer else "f"
    if result.dtype.kind not in expected_kinds:
        kind = "integer" if integer else "floating-point"
        raise CatalogError(f"column {column!r} must contain {kind} values, got {result.dtype}")
    if not integer and not np.all(np.isfinite(result)):
        raise CatalogError(f"column {column!r} contains non-finite values")
    return result


def _index_array(frame: Any, column: str, rows: int) -> np.ndarray:
    if column not in frame.columns:
        raise CatalogError(f"parquet is missing required column {column!r}")
    result = np.asarray(frame[column].to_numpy())
    if result.shape != (rows,) or result.dtype.kind not in "iu":
        raise CatalogError(f"column {column!r} must be an integer vector of length {rows}")
    return result.astype(np.int64, copy=False)


def _read_episode(
    dataset: _DatasetSpec,
    episode: _EpisodeSpec,
    global_offset: int,
) -> tuple[dict[str, np.ndarray], str]:
    source_sha256, identity = _stable_sha256(episode.parquet)
    try:
        import pandas as pd

        frame = pd.read_parquet(episode.parquet, columns=list(PARQUET_COLUMNS))
    except Exception as exc:
        raise CatalogError(f"cannot read episode parquet {episode.parquet}: {exc}") from exc
    after = episode.parquet.stat()
    if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise CatalogError(f"source changed while reading: {episode.parquet}")

    rows = len(frame)
    if rows != episode.frames:
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: metadata says {episode.frames} "
            f"frames, parquet has {rows}"
        )

    state = _numeric_vector(frame, STATE_COLUMN, rows, JOINT_COUNT)
    _numeric_vector(frame, ACTION_COLUMN, rows, JOINT_COUNT)
    root_orientation = _numeric_vector(frame, ROOT_COLUMN, rows, 4)
    init_base = _numeric_vector(frame, INIT_BASE_COLUMN, rows, 4)
    if np.any(np.linalg.norm(root_orientation, axis=1) <= 1e-12):
        raise CatalogError(f"{dataset.name} episode {episode.episode_index}: zero root quaternion")
    if np.any(np.linalg.norm(init_base, axis=1) <= 1e-12):
        raise CatalogError(f"{dataset.name} episode {episode.episode_index}: zero init-base quaternion")
    if not np.array_equal(init_base, np.broadcast_to(init_base[0], init_base.shape)):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: init_base_quat changes within episode"
        )

    tactile: dict[str, np.ndarray] = {}
    for short_name, column in TACTILE_COLUMNS.items():
        values = _numeric_vector(frame, column, rows, TACTILE_WIDTH, integer=True)
        if values.dtype != np.uint8:
            raise CatalogError(f"column {column!r} must be stored as uint8, got {values.dtype}")
        tactile[short_name] = values

    frame_index = _index_array(frame, "frame_index", rows)
    episode_index = _index_array(frame, "episode_index", rows)
    global_index = _index_array(frame, "index", rows)
    task_index = _index_array(frame, "task_index", rows)
    expected_frames = np.arange(rows, dtype=np.int64)
    if not np.array_equal(frame_index, expected_frames):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: frame_index must be contiguous from zero"
        )
    if not np.all(episode_index == episode.episode_index):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: episode_index column mismatch"
        )
    if not np.array_equal(global_index, global_offset + expected_frames):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: global index column mismatch"
        )
    if not np.all(task_index == episode.task_index):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: task_index column mismatch"
        )

    if "timestamp" not in frame.columns:
        raise CatalogError("parquet is missing required column 'timestamp'")
    raw_timestamps = np.asarray(frame["timestamp"].to_numpy())
    if raw_timestamps.shape != (rows,) or raw_timestamps.dtype.kind != "f":
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: timestamp must be a float vector"
        )
    timestamps = raw_timestamps.astype(np.float64, copy=False)
    if not np.all(np.isfinite(timestamps)):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: invalid timestamp column"
        )
    expected_timestamps = expected_frames.astype(np.float64) / dataset.fps
    if not np.allclose(timestamps, expected_timestamps, rtol=0.0, atol=1e-6):
        raise CatalogError(
            f"{dataset.name} episode {episode.episode_index}: timestamps do not match frame_index/fps"
        )

    payload = {
        "state": state.astype(np.float32),
        "root_orientation": root_orientation.astype(np.float32),
        "init_base_quat": init_base[0].astype(np.float32),
        "vest": tactile["vest"],
        "left_arm": tactile["left_arm"],
        "right_arm": tactile["right_arm"],
        "joint_names": np.asarray(dataset.joint_names, dtype=np.str_),
        "fps": np.asarray([dataset.fps], dtype=np.float32),
        "timestamps": timestamps,
        "episode_index": np.asarray([episode.episode_index], dtype=np.int64),
        "source_sha256": np.asarray(source_sha256, dtype=np.str_),
        "conversion_version": np.asarray(CONVERSION_VERSION, dtype=np.str_),
    }
    return payload, source_sha256


def _canonical_sha256(value: Any) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _joint_names_sha256(joint_names: Sequence[str]) -> str:
    return _canonical_sha256(list(joint_names))


def _cache_key(
    source_sha256: str,
    *,
    fps: float,
    joint_names: Sequence[str],
) -> str:
    return _canonical_sha256(
        {
            "conversion_version": CONVERSION_VERSION,
            "fps": fps,
            "joint_names": list(joint_names),
            "source_sha256": source_sha256,
        }
    )


def _validate_cached_npz(
    path: Path,
    *,
    source_sha256: str,
    episode_index: int,
    frames: int,
    expected: Mapping[str, np.ndarray],
) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "state",
                "root_orientation",
                "init_base_quat",
                "vest",
                "left_arm",
                "right_arm",
                "joint_names",
                "fps",
                "timestamps",
                "episode_index",
                "source_sha256",
                "conversion_version",
            }
            if not required.issubset(data.files):
                return False
            if str(np.asarray(data["source_sha256"]).item()) != source_sha256:
                return False
            if str(np.asarray(data["conversion_version"]).item()) != CONVERSION_VERSION:
                return False
            cached_episode_index = np.asarray(data["episode_index"])
            if cached_episode_index.shape != (1,) or int(cached_episode_index[0]) != episode_index:
                return False
            if np.asarray(data["state"]).shape != (frames, JOINT_COUNT):
                return False
            if np.asarray(data["root_orientation"]).shape != (frames, 4):
                return False
            if np.asarray(data["init_base_quat"]).shape != (4,):
                return False
            if np.asarray(data["joint_names"]).shape != (JOINT_COUNT,):
                return False
            if np.asarray(data["timestamps"]).shape != (frames,):
                return False
            for name in TACTILE_COLUMNS:
                values = np.asarray(data[name])
                if values.shape != (frames, TACTILE_WIDTH) or values.dtype != np.uint8:
                    return False
            for name, expected_value in expected.items():
                if name not in data.files or not np.array_equal(
                    np.asarray(data[name]), np.asarray(expected_value)
                ):
                    return False
    except (OSError, ValueError, KeyError, IndexError, EOFError):
        return False
    return True


def _atomic_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _external_cache(cache_root: str | Path, sources: Iterable[Path]) -> Path:
    requested = Path(cache_root).expanduser()
    lexical = Path(os.path.abspath(requested))
    try:
        planned = requested.resolve(strict=False)
    except RuntimeError as exc:
        raise CatalogError(f"cannot resolve cache root: {requested}: {exc}") from exc
    for source in sources:
        if _is_within(lexical, source) or _is_within(planned, source):
            raise CatalogError(f"cache root must not be inside source dataset {source}: {planned}")
    try:
        requested.mkdir(parents=True, exist_ok=True)
        resolved = requested.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CatalogError(f"cannot create cache root: {requested}: {exc}") from exc
    if not resolved.is_dir():
        raise CatalogError(f"cache root is not a directory: {resolved}")
    for source in sources:
        if _is_within(resolved, source):
            raise CatalogError(f"cache root must not be inside source dataset {source}: {resolved}")
    return resolved


def catalog_fingerprint(datasets: Sequence[Mapping[str, Any]]) -> str:
    """Hash the complete source and cache identity represented by runtime datasets."""
    source_view = []
    for dataset in datasets:
        source_view.append(
            {
                "name": dataset["name"],
                "task": dataset["task"],
                "total_frames": dataset["total_frames"],
                "joint_names_sha256": dataset["joint_names_sha256"],
                "episodes": [
                    {
                        "episode_index": episode["episode_index"],
                        "frames": episode["frames"],
                        "fps": episode["fps"],
                        "duration": episode["duration"],
                        "task": episode["task"],
                        "npz": episode["npz"],
                        "source_sha256": episode["source_sha256"],
                        "npz_sha256": episode["npz_sha256"],
                    }
                    for episode in dataset["episodes"]
                ],
            }
        )
    return _canonical_sha256(
        {
            "catalog_version": CATALOG_VERSION,
            "conversion_version": CONVERSION_VERSION,
            "datasets": source_view,
        }
    )


def _build_from_sources(sources: Sequence[Path], cache_root: str | Path) -> dict[str, Any]:
    specs = tuple(_parse_dataset(source) for source in sources)
    cache = _external_cache(cache_root, sources)
    dataset_entries: list[dict[str, Any]] = []

    for dataset in specs:
        episode_entries: list[dict[str, Any]] = []
        joint_names_sha256 = _joint_names_sha256(dataset.joint_names)
        global_offset = 0
        for episode in dataset.episodes:
            payload, source_sha256 = _read_episode(dataset, episode, global_offset)
            key = _cache_key(
                source_sha256,
                fps=dataset.fps,
                joint_names=dataset.joint_names,
            )
            relative_npz = PurePosixPath(dataset.name) / (
                f"episode_{episode.episode_index:06d}-{key}.npz"
            )
            target = cache.joinpath(*relative_npz.parts)
            resolved_target = target.resolve(strict=False)
            if not _is_within(resolved_target, cache):
                raise CatalogError(f"cache target escapes cache root: {target} -> {resolved_target}")
            if target.is_symlink():
                raise CatalogError(f"cache target must not be a symlink: {target}")
            if not target.is_file() or not _validate_cached_npz(
                target,
                source_sha256=source_sha256,
                episode_index=episode.episode_index,
                frames=episode.frames,
                expected=payload,
            ):
                try:
                    _atomic_npz(target, payload)
                except OSError as exc:
                    raise CatalogError(f"cannot write cache file {target}: {exc}") from exc
                if not _validate_cached_npz(
                    target,
                    source_sha256=source_sha256,
                    episode_index=episode.episode_index,
                    frames=episode.frames,
                    expected=payload,
                ):
                    raise CatalogError(f"new cache file failed validation: {target}")
            npz_sha256, _ = _stable_sha256(target)
            episode_entries.append(
                {
                    "episode_index": episode.episode_index,
                    "frames": episode.frames,
                    "fps": dataset.fps,
                    "duration": episode.frames / dataset.fps,
                    "task": episode.task,
                    "npz": relative_npz.as_posix(),
                    "source_sha256": source_sha256,
                    "npz_sha256": npz_sha256,
                }
            )
            global_offset += episode.frames
        if global_offset != dataset.total_frames:
            raise CatalogError(f"{dataset.name}: converted row count does not match total_frames")
        dataset_entries.append(
            {
                "name": dataset.name,
                "task": dataset.task,
                "total_frames": dataset.total_frames,
                "joint_names_sha256": joint_names_sha256,
                "episodes": episode_entries,
            }
        )

    return {
        "version": CATALOG_VERSION,
        "readonly": True,
        "source_digest": catalog_fingerprint(dataset_entries),
        "cache_root": cache.as_posix(),
        "datasets": dataset_entries,
    }


def build_catalog(
    dataset_roots: Sequence[str | Path], cache_root: str | Path
) -> dict[str, Any]:
    """Validate sources and prepare cache files, returning an in-memory catalog."""
    sources = discover_datasets(dataset_roots)
    return _build_from_sources(sources, cache_root)


def prepare_catalog(
    dataset_roots: Sequence[str | Path],
    cache_root: str | Path,
    catalog_out: str | Path,
) -> dict[str, Any]:
    """Build the cache and atomically publish its runtime catalog JSON."""
    sources = discover_datasets(dataset_roots)
    output = Path(catalog_out).expanduser().resolve(strict=False)
    for source in sources:
        if _is_within(output, source):
            raise CatalogError(f"catalog output must not be inside source dataset {source}: {output}")
    catalog = _build_from_sources(sources, cache_root)
    try:
        _atomic_json(output, catalog)
    except OSError as exc:
        raise CatalogError(f"cannot write catalog {output}: {exc}") from exc
    return catalog


__all__ = [
    "CATALOG_VERSION",
    "CONVERSION_VERSION",
    "CatalogError",
    "build_catalog",
    "catalog_fingerprint",
    "discover_datasets",
    "prepare_catalog",
]
