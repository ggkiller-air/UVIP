"""Strong, read-only integrity manifests for replay source datasets.

The manifest deliberately excludes access time: reading a source may update
``atime`` on some mounts.  Content, namespace, and all other relevant inode
metadata are recorded and compared.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Iterable


SCHEMA_VERSION = 1
HASH_ALGORITHM = "sha256"
_HASH_CHUNK_SIZE = 1024 * 1024


class IntegrityError(RuntimeError):
    """Raised when a source or saved manifest cannot be trusted."""


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _metadata(file_stat: os.stat_result) -> dict[str, int]:
    return {
        "dev": int(file_stat.st_dev),
        "inode": int(file_stat.st_ino),
        "mode": int(file_stat.st_mode),
        "uid": int(file_stat.st_uid),
        "gid": int(file_stat.st_gid),
        "size": int(file_stat.st_size),
        "mtime_ns": int(file_stat.st_mtime_ns),
        "ctime_ns": int(file_stat.st_ctime_ns),
    }


def _same_metadata(left: os.stat_result, right: os.stat_result) -> bool:
    return _metadata(left) == _metadata(right)


def _resolved_root(path: str | Path) -> Path:
    candidate = Path(path).expanduser().absolute()
    try:
        direct_stat = candidate.lstat()
    except FileNotFoundError as exc:
        raise IntegrityError(f"dataset root does not exist: {candidate}") from exc
    if stat.S_ISLNK(direct_stat.st_mode):
        raise IntegrityError(f"dataset root must not be a symlink: {candidate}")
    if not stat.S_ISDIR(direct_stat.st_mode):
        raise IntegrityError(f"dataset root is not a directory: {candidate}")
    return candidate.resolve(strict=True)


def _normalise_roots(roots: Iterable[str | Path]) -> list[Path]:
    resolved = sorted((_resolved_root(root) for root in roots), key=lambda item: str(item))
    if not resolved:
        raise IntegrityError("at least one dataset root is required")
    if len(set(resolved)) != len(resolved):
        raise IntegrityError("duplicate dataset roots resolve to the same directory")
    return resolved


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _hash_regular_file(path: Path) -> tuple[dict[str, int], str]:
    path_before = path.stat(follow_symlinks=False)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise IntegrityError(f"cannot open source file read-only: {path}: {exc}") from exc
    try:
        fd_before = os.fstat(descriptor)
        if not stat.S_ISREG(fd_before.st_mode):
            raise IntegrityError(f"source entry is not a regular file: {path}")
        if not _same_metadata(path_before, fd_before):
            raise IntegrityError(f"source file changed while it was opened: {path}")

        hasher = hashlib.sha256()
        while True:
            block = os.read(descriptor, _HASH_CHUNK_SIZE)
            if not block:
                break
            hasher.update(block)

        fd_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)

    path_after = path.stat(follow_symlinks=False)
    if not _same_metadata(fd_before, fd_after) or not _same_metadata(fd_after, path_after):
        raise IntegrityError(f"source file changed while it was hashed: {path}")
    return _metadata(fd_after), hasher.hexdigest()


def _scan_directory(root: Path, relative: Path, records: list[dict[str, object]]) -> None:
    path = root if relative == Path(".") else root / relative
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise IntegrityError(f"source entry is not a directory: {path}")

    try:
        with os.scandir(path) as iterator:
            children = sorted(iterator, key=lambda entry: entry.name)
    except OSError as exc:
        raise IntegrityError(f"cannot list source directory: {path}: {exc}") from exc

    directory_entries: list[dict[str, str]] = []
    child_specs: list[tuple[str, Path]] = []
    for child in children:
        child_stat = child.stat(follow_symlinks=False)
        if stat.S_ISLNK(child_stat.st_mode):
            raise IntegrityError(f"symlinks are not permitted in dataset sources: {child.path}")
        if stat.S_ISDIR(child_stat.st_mode):
            kind = "directory"
        elif stat.S_ISREG(child_stat.st_mode):
            kind = "file"
        else:
            raise IntegrityError(f"special files are not permitted in dataset sources: {child.path}")
        directory_entries.append({"name": child.name, "type": kind})
        child_relative = Path(child.name) if relative == Path(".") else relative / child.name
        child_specs.append((kind, child_relative))

    after_listing = path.stat(follow_symlinks=False)
    if not _same_metadata(before, after_listing):
        raise IntegrityError(f"source directory changed while it was listed: {path}")

    directory_record: dict[str, object] = {
        "type": "directory",
        "relpath": "." if relative == Path(".") else relative.as_posix(),
        **_metadata(after_listing),
        "entries": directory_entries,
    }
    records.append(directory_record)

    for kind, child_relative in child_specs:
        child_path = root / child_relative
        if kind == "directory":
            _scan_directory(root, child_relative, records)
        else:
            metadata, content_digest = _hash_regular_file(child_path)
            records.append(
                {
                    "type": "file",
                    "relpath": child_relative.as_posix(),
                    **metadata,
                    "sha256": content_digest,
                }
            )

    after_children = path.stat(follow_symlinks=False)
    if not _same_metadata(after_listing, after_children):
        raise IntegrityError(f"source directory changed while it was scanned: {path}")


def snapshot_root(root: str | Path) -> dict[str, object]:
    """Return a canonical manifest and digest for one source root."""
    resolved = _resolved_root(root)
    records: list[dict[str, object]] = []
    _scan_directory(resolved, Path("."), records)
    payload: dict[str, object] = {
        "name": resolved.name,
        "path": str(resolved),
        "records": records,
    }
    return {**payload, "root_digest": _digest(payload)}


def _manifest_body(roots: Iterable[Path]) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "roots": [snapshot_root(root) for root in roots],
    }


def build_manifest(roots: Iterable[str | Path]) -> dict[str, object]:
    """Build a deterministic manifest after two identical complete scans."""
    normalised = _normalise_roots(roots)
    first = _manifest_body(normalised)
    second = _manifest_body(normalised)
    first_digest = _digest(first)
    second_digest = _digest(second)
    if first_digest != second_digest:
        first_records = first["roots"]
        second_records = second["roots"]
        assert isinstance(first_records, list) and isinstance(second_records, list)
        first_roots = {root["path"]: root["root_digest"] for root in first_records}
        second_roots = {root["path"]: root["root_digest"] for root in second_records}
        changed = sorted(
            path
            for path in first_roots.keys() | second_roots.keys()
            if first_roots.get(path) != second_roots.get(path)
        )
        raise IntegrityError(
            "source changed between complete manifest scans: "
            f"changed_roots={changed} first={first_digest} second={second_digest}"
        )
    return {**second, "manifest_digest": second_digest}


def _validate_saved_manifest(manifest: object) -> dict[str, object]:
    if not isinstance(manifest, dict):
        raise IntegrityError("saved manifest must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise IntegrityError(f"unsupported manifest schema: {manifest.get('schema_version')!r}")
    if manifest.get("hash_algorithm") != HASH_ALGORITHM:
        raise IntegrityError(f"unsupported hash algorithm: {manifest.get('hash_algorithm')!r}")
    roots = manifest.get("roots")
    if not isinstance(roots, list) or not roots:
        raise IntegrityError("saved manifest contains no roots")

    for root in roots:
        if not isinstance(root, dict) or not isinstance(root.get("records"), list):
            raise IntegrityError("saved manifest contains an invalid root record")
        root_body = {key: value for key, value in root.items() if key != "root_digest"}
        if root.get("root_digest") != _digest(root_body):
            raise IntegrityError(f"saved root manifest digest is invalid: {root.get('path')}")

    body = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if manifest.get("manifest_digest") != _digest(body):
        raise IntegrityError("saved manifest digest is invalid")
    return manifest


def load_snapshot(path: str | Path) -> dict[str, object]:
    snapshot = Path(path).expanduser()
    try:
        with snapshot.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"cannot read saved manifest {snapshot}: {exc}") from exc
    return _validate_saved_manifest(value)


def write_snapshot(roots: Iterable[str | Path], output: str | Path) -> dict[str, object]:
    """Create a manifest and atomically write it outside every source root."""
    normalised = _normalise_roots(roots)
    destination = Path(output).expanduser().absolute().resolve(strict=False)
    if any(_inside(destination, root) for root in normalised):
        raise IntegrityError(f"snapshot output must be outside dataset roots: {destination}")

    manifest = build_manifest(normalised)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return manifest


def verify_snapshot(
    snapshot: str | Path, roots: Iterable[str | Path] | None = None
) -> tuple[bool, dict[str, object], dict[str, object]]:
    """Re-scan sources and compare their canonical root and overall digests."""
    expected = load_snapshot(snapshot)
    expected_roots = expected["roots"]
    assert isinstance(expected_roots, list)
    selected = list(roots) if roots is not None else [root["path"] for root in expected_roots]
    actual = build_manifest(selected)

    expected_paths = [root["path"] for root in expected_roots]
    actual_roots = actual["roots"]
    assert isinstance(actual_roots, list)
    actual_paths = [root["path"] for root in actual_roots]
    if expected_paths != actual_paths:
        raise IntegrityError(
            f"verified roots differ from snapshot: expected {expected_paths}, got {actual_paths}"
        )
    matches = expected["manifest_digest"] == actual["manifest_digest"]
    return matches, expected, actual


def probe_root_read_only(root: str | Path) -> Path:
    """Require an OS-level EROFS response when opening a source for writing.

    The probe never writes bytes and never creates an entry.  If the source is
    accidentally writable, opening an existing file succeeds and the probe
    fails without changing that file.
    """
    resolved = _resolved_root(root)
    target = next(
        (
            candidate
            for candidate in sorted(resolved.rglob("*"), key=lambda item: item.as_posix())
            if candidate.is_file() and not candidate.is_symlink()
        ),
        None,
    )
    if target is None:
        raise IntegrityError(f"cannot probe an empty dataset root: {resolved}")

    flags = os.O_WRONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags)
    except OSError as exc:
        if exc.errno == errno.EROFS:
            return target
        raise IntegrityError(
            f"read-only probe expected EROFS for {target}, got errno {exc.errno}: {exc}"
        ) from exc
    else:
        os.close(descriptor)
        raise IntegrityError(f"dataset source is writable inside sandbox: {target}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    snapshot = subparsers.add_parser("snapshot", help="hash sources and save a manifest")
    snapshot.add_argument("--root", action="append", required=True, type=Path)
    snapshot.add_argument("--output", required=True, type=Path)

    verify = subparsers.add_parser("verify", help="compare sources with a saved manifest")
    verify.add_argument("--snapshot", required=True, type=Path)
    verify.add_argument("--root", action="append", type=Path)

    probe = subparsers.add_parser(
        "probe-read-only", help="require EROFS for every source inside the sandbox"
    )
    probe.add_argument("--root", action="append", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "snapshot":
            manifest = write_snapshot(args.root, args.output)
            print(
                f"[source-integrity] snapshot={args.output} "
                f"roots={len(manifest['roots'])} digest={manifest['manifest_digest']}",
                flush=True,
            )
            return 0
        if args.command == "verify":
            matches, expected, actual = verify_snapshot(args.snapshot, args.root)
            if matches:
                print(
                    f"[source-integrity] VERIFIED roots={len(actual['roots'])} "
                    f"digest={actual['manifest_digest']}",
                    flush=True,
                )
                return 0
            expected_by_path = {root["path"]: root["root_digest"] for root in expected["roots"]}
            actual_by_path = {root["path"]: root["root_digest"] for root in actual["roots"]}
            changed = [
                path
                for path in expected_by_path
                if expected_by_path.get(path) != actual_by_path.get(path)
            ]
            print(
                f"[source-integrity] MISMATCH changed_roots={changed} "
                f"expected={expected['manifest_digest']} actual={actual['manifest_digest']}",
                file=sys.stderr,
                flush=True,
            )
            return 2
        if args.command == "probe-read-only":
            for root in args.root:
                target = probe_root_read_only(root)
                print(f"[source-integrity] EROFS verified: {target}", flush=True)
            return 0
    except IntegrityError as exc:
        print(f"[source-integrity] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
