#!/usr/bin/env python3
"""Create a corrected dataset copy with left/right tactile arm labels swapped.

The source dataset is treated as immutable. The corrected dataset is first
built in a temporary sibling directory and is only renamed to the requested
destination after all validation passes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import uuid

import pyarrow.parquet as pq


LEFT_KEY = "observation.tactile_left_arm"
RIGHT_KEY = "observation.tactile_right_arm"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source LeRobot dataset directory")
    parser.add_argument("destination", type=Path, help="new corrected dataset directory")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the source and print the planned changes without writing",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(source: Path) -> dict[str, str]:
    return {
        str(path.relative_to(source)): sha256_file(path)
        for path in sorted(source.rglob("*"))
        if path.is_file()
    }


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_source(source: Path) -> list[Path]:
    if not source.is_dir():
        raise ValueError(f"source dataset does not exist: {source}")

    stats_path = source / "meta" / "episodes_stats.jsonl"
    if not stats_path.is_file():
        raise ValueError(f"missing episode statistics: {stats_path}")

    parquet_paths = sorted(source.glob("data/chunk-*/episode_*.parquet"))
    if not parquet_paths:
        raise ValueError(f"no episode parquet files found under: {source}")

    for path in parquet_paths:
        names = pq.read_schema(path).names
        missing = [key for key in (LEFT_KEY, RIGHT_KEY) if key not in names]
        if missing:
            raise ValueError(f"{path} is missing tactile columns: {missing}")

    stats_rows = load_jsonl(stats_path)
    if len(stats_rows) != len(parquet_paths):
        raise ValueError(
            f"statistics/parquet count mismatch: {len(stats_rows)} != {len(parquet_paths)}"
        )
    for row in stats_rows:
        stats = row.get("stats", {})
        missing = [key for key in (LEFT_KEY, RIGHT_KEY) if key not in stats]
        if missing:
            raise ValueError(
                f"episode {row.get('episode_index')} statistics missing keys: {missing}"
            )

    return parquet_paths


def swap_parquet(path: Path) -> None:
    table = pq.read_table(path)
    left_index = table.schema.get_field_index(LEFT_KEY)
    right_index = table.schema.get_field_index(RIGHT_KEY)
    left_values = table.column(left_index)
    right_values = table.column(right_index)

    swapped = table.set_column(left_index, table.schema.field(left_index), right_values)
    swapped = swapped.set_column(right_index, table.schema.field(right_index), left_values)

    temporary = path.with_name(f".{path.name}.swap-{uuid.uuid4().hex}.tmp")
    pq.write_table(swapped, temporary)
    temporary.replace(path)


def swap_episode_stats(path: Path) -> None:
    rows = load_jsonl(path)
    for row in rows:
        stats = row["stats"]
        stats[LEFT_KEY], stats[RIGHT_KEY] = stats[RIGHT_KEY], stats[LEFT_KEY]

    temporary = path.with_name(f".{path.name}.swap-{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    temporary.replace(path)


def verify_corrected(source: Path, corrected: Path, parquet_paths: list[Path]) -> None:
    for source_path in parquet_paths:
        relative = source_path.relative_to(source)
        corrected_path = corrected / relative
        original = pq.read_table(source_path)
        swapped = pq.read_table(corrected_path)

        if original.schema != swapped.schema or original.num_rows != swapped.num_rows:
            raise RuntimeError(f"schema or row count changed unexpectedly: {relative}")
        for name in original.column_names:
            expected_name = RIGHT_KEY if name == LEFT_KEY else LEFT_KEY if name == RIGHT_KEY else name
            if not swapped[name].equals(original[expected_name]):
                raise RuntimeError(f"column verification failed for {relative}: {name}")

    source_stats = load_jsonl(source / "meta" / "episodes_stats.jsonl")
    corrected_stats = load_jsonl(corrected / "meta" / "episodes_stats.jsonl")
    if len(source_stats) != len(corrected_stats):
        raise RuntimeError("episode statistics row count changed")
    for original, swapped in zip(source_stats, corrected_stats, strict=True):
        original_stats = original["stats"]
        swapped_stats = swapped["stats"]
        if swapped_stats[LEFT_KEY] != original_stats[RIGHT_KEY]:
            raise RuntimeError("left-arm statistics were not swapped correctly")
        if swapped_stats[RIGHT_KEY] != original_stats[LEFT_KEY]:
            raise RuntimeError("right-arm statistics were not swapped correctly")


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()

    if source == destination:
        raise ValueError("source and destination must be different directories")
    if destination.exists():
        raise ValueError(f"destination already exists; refusing to overwrite: {destination}")

    parquet_paths = validate_source(source)
    print(f"Source:      {source}")
    print(f"Destination: {destination}")
    print(f"Episodes:    {len(parquet_paths)}")
    print(f"Swap:        {LEFT_KEY} <-> {RIGHT_KEY}")
    if args.dry_run:
        print("Dry run passed; no files written.")
        return 0

    before_manifest = source_manifest(source)
    temporary_destination = destination.with_name(
        f".{destination.name}.building-{uuid.uuid4().hex}"
    )
    try:
        shutil.copytree(source, temporary_destination, copy_function=shutil.copy2)
        for source_path in parquet_paths:
            swap_parquet(temporary_destination / source_path.relative_to(source))
        swap_episode_stats(temporary_destination / "meta" / "episodes_stats.jsonl")

        verify_corrected(source, temporary_destination, parquet_paths)
        after_manifest = source_manifest(source)
        if before_manifest != after_manifest:
            raise RuntimeError("source dataset changed during correction; aborting")

        correction_record = {
            "correction": "swap_tactile_arm_labels",
            "source_dataset": str(source),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "swapped_columns": [LEFT_KEY, RIGHT_KEY],
            "source_sha256": before_manifest,
        }
        record_path = temporary_destination / "meta" / "tactile_label_correction.json"
        with record_path.open("w", encoding="utf-8") as stream:
            json.dump(correction_record, stream, indent=2, sort_keys=True)
            stream.write("\n")

        temporary_destination.replace(destination)
    except BaseException:
        if temporary_destination.exists():
            shutil.rmtree(temporary_destination)
        raise

    print(f"Corrected dataset created and verified: {destination}")
    print("Source dataset hash manifest is unchanged.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
