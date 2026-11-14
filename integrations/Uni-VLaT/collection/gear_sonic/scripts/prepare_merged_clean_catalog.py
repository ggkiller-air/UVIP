#!/usr/bin/env python3
"""Validate merged-clean LeRobot datasets and prepare a read-only replay catalog."""

from __future__ import annotations

import argparse
from pathlib import Path

from gear_sonic.tactile_3d.catalog import CatalogError, prepare_catalog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        action="append",
        required=True,
        type=Path,
        help="Explicit root to scan for *merged_clean directories; may be repeated",
    )
    parser.add_argument(
        "--cache-root",
        required=True,
        type=Path,
        help="External directory for content-addressed NPZ files",
    )
    parser.add_argument(
        "--catalog-out",
        required=True,
        type=Path,
        help="JSON catalog path, published atomically after all validation succeeds",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        catalog = prepare_catalog(args.dataset_root, args.cache_root, args.catalog_out)
    except CatalogError as exc:
        raise SystemExit(f"[merged-clean-catalog] ERROR: {exc}") from exc
    episode_count = sum(len(dataset["episodes"]) for dataset in catalog["datasets"])
    print(
        f"[merged-clean-catalog] wrote {args.catalog_out.resolve()} "
        f"({len(catalog['datasets'])} datasets, {episode_count} episodes, "
        f"source_digest={catalog['source_digest']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
