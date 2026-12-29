"""Check one local ModelScope export without importing torch or contacting the hub."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size != size:
        raise ValueError(
            f"{path} size mismatch. Check for partial files and LFS pointers."
        )
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
        actual = h.hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def check_sources():
    base = HERE / "reference"
    for repo, info in read(base / "sources.json").items():
        for name, digest in info["files"].items():
            verify(base / repo / name, digest)


def check(epoch):
    """Validate the task, method, epoch and common files as a unit."""
    task, method, name = epoch.parts[-3:]
    prefix = f"{task}/{method}/"
    common = {}
    selected = {}
    for key, data in read(HERE / "weights.json").items():
        if not key.startswith(prefix):
            continue
        rel = key[len(prefix) :]
        if rel.startswith(name + "/"):
            selected[rel] = data
        elif not rel.startswith("epoch-"):
            common[rel] = data
    if len(selected) != 6 or not name.startswith("epoch-"):
        raise ValueError(f"Unknown export {epoch}. Expected <task>/<method>/epoch-NNNN")
    for rel, (size, sha) in (common | selected).items():
        verify(epoch.parent / rel, sha, size)
    cfg = read(
        epoch.parent / ("config.json" if method == "pi05" else "deployment.json")
    )
    ckpt = read(epoch / "checkpoint.json")
    if (cfg["task"], cfg["model"], ckpt["epoch"]) != (task, method, int(name[6:])):
        raise ValueError("Checkpoint does not match directory")
    return cfg


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("epoch", type=Path, nargs="?")
    args = cli.parse_args()
    check_sources()
    print("Official source snapshots verified")
    if args.epoch:
        cfg = check(args.epoch.resolve())
        print("Weights verified", cfg["task"], cfg["model"], args.epoch.name)
