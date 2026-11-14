"""Verify a copied training dataset against its preparation manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def verify(dataset, assets):
    dataset = dataset.resolve()
    marker = assets / "REMOTE_DATASET_VERIFIED.json"
    if marker.exists():
        marker.unlink()
    manifest_path = assets / "dataset_manifest.json"
    entries = json.loads(manifest_path.read_text())
    if not entries:
        raise ValueError("Empty dataset manifest")
    for relative, expected in entries.items():
        path = (dataset / relative).resolve()
        if dataset not in path.parents:
            raise ValueError(f"Path outside dataset: {relative}")
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Dataset mismatch: {relative}")
    record = dict(manifest_sha256=digest(manifest_path), files=len(entries))
    marker.write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset, args.assets), indent=2))
