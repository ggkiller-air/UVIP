from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from gear_sonic.tactile_3d import source_integrity


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "gear_sonic" / "scripts" / "run_merged_clean_3d.sh"


def _make_dataset(parent: Path, name: str) -> Path:
    root = parent / f"{name}_merged_clean"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1, "total_frames": 1}), encoding="utf-8"
    )
    (root / "data" / "chunk-000" / "episode_000000.parquet").write_bytes(
        b"read-only-test-payload"
    )
    return root


class SourceIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.roots = [_make_dataset(self.base, name) for name in ("alpha", "beta", "gamma")]
        self.cache = self.base / "external-cache"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_manifest_is_canonical_and_records_required_metadata(self) -> None:
        first = source_integrity.build_manifest(reversed(self.roots))
        second = source_integrity.build_manifest(self.roots)
        self.assertEqual(first, second)
        self.assertEqual(len(first["roots"]), 3)
        self.assertEqual(len(first["manifest_digest"]), 64)

        records = first["roots"][0]["records"]
        file_record = next(record for record in records if record["type"] == "file")
        required = {
            "relpath",
            "dev",
            "inode",
            "mode",
            "uid",
            "gid",
            "size",
            "mtime_ns",
            "ctime_ns",
            "sha256",
        }
        self.assertTrue(required.issubset(file_record))
        self.assertNotIn("atime", file_record)
        self.assertNotIn("atime_ns", file_record)
        self.assertEqual(len(file_record["sha256"]), 64)

        root_directory = next(record for record in records if record["relpath"] == ".")
        self.assertEqual(root_directory["type"], "directory")
        self.assertEqual(
            root_directory["entries"],
            [{"name": "data", "type": "directory"}, {"name": "meta", "type": "directory"}],
        )

    def test_manifest_requires_two_identical_complete_scans(self) -> None:
        with mock.patch.object(
            source_integrity,
            "snapshot_root",
            wraps=source_integrity.snapshot_root,
        ) as snapshot:
            source_integrity.build_manifest(self.roots)
        self.assertEqual(snapshot.call_count, 2 * len(self.roots))

        real_snapshot = source_integrity.snapshot_root
        scan_count = 0

        def mutate_after_first_scan(root: Path) -> dict[str, object]:
            nonlocal scan_count
            result = real_snapshot(root)
            scan_count += 1
            if scan_count == len(self.roots):
                (self.roots[0] / "meta" / "info.json").write_text(
                    "changed between scans", encoding="utf-8"
                )
            return result

        with mock.patch.object(
            source_integrity,
            "snapshot_root",
            side_effect=mutate_after_first_scan,
        ):
            with self.assertRaisesRegex(
                source_integrity.IntegrityError,
                "changed between complete manifest scans",
            ):
                source_integrity.build_manifest(self.roots)

    def test_snapshot_verifies_and_detects_content_changed_with_restored_mtime(self) -> None:
        snapshot = self.cache / "before.json"
        source_integrity.write_snapshot(self.roots, snapshot)
        matches, expected, actual = source_integrity.verify_snapshot(snapshot)
        self.assertTrue(matches)
        self.assertEqual(expected["manifest_digest"], actual["manifest_digest"])

        target = self.roots[0] / "meta" / "info.json"
        original_stat = target.stat()
        original = target.read_bytes()
        replacement = bytes((value + 1) % 256 for value in original)
        self.assertEqual(len(original), len(replacement))
        target.write_bytes(replacement)
        os.utime(
            target,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )

        matches, expected, actual = source_integrity.verify_snapshot(snapshot)
        self.assertFalse(matches)
        self.assertNotEqual(expected["manifest_digest"], actual["manifest_digest"])

    def test_directory_entry_change_is_detected(self) -> None:
        snapshot = self.cache / "before.json"
        source_integrity.write_snapshot(self.roots, snapshot)
        (self.roots[1] / "meta" / "unexpected.json").write_text("{}", encoding="utf-8")
        matches, _, _ = source_integrity.verify_snapshot(snapshot)
        self.assertFalse(matches)

    def test_snapshot_cannot_be_written_inside_a_source(self) -> None:
        with self.assertRaisesRegex(source_integrity.IntegrityError, "outside dataset roots"):
            source_integrity.write_snapshot(
                self.roots,
                self.roots[0] / "meta" / "integrity.json",
            )
        self.assertFalse((self.roots[0] / "meta" / "integrity.json").exists())

    def test_symlinks_are_rejected(self) -> None:
        link = self.roots[0] / "meta" / "escaped"
        try:
            link.symlink_to(self.cache)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(source_integrity.IntegrityError, "symlinks are not permitted"):
            source_integrity.build_manifest(self.roots)

    def test_tampered_saved_manifest_is_rejected(self) -> None:
        snapshot = self.cache / "before.json"
        source_integrity.write_snapshot(self.roots, snapshot)
        value = json.loads(snapshot.read_text(encoding="utf-8"))
        value["roots"][0]["records"][0]["size"] += 1
        snapshot.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(source_integrity.IntegrityError, "digest is invalid"):
            source_integrity.load_snapshot(snapshot)

    def test_read_only_probe_requires_erofs_and_never_writes(self) -> None:
        target = self.roots[0] / "data" / "chunk-000" / "episode_000000.parquet"
        before = hashlib.sha256(target.read_bytes()).hexdigest()
        with self.assertRaisesRegex(source_integrity.IntegrityError, "source is writable"):
            source_integrity.probe_root_read_only(self.roots[0])
        self.assertEqual(before, hashlib.sha256(target.read_bytes()).hexdigest())

        erofs = OSError(errno.EROFS, os.strerror(errno.EROFS))
        with mock.patch.object(source_integrity.os, "open", side_effect=erofs):
            probed = source_integrity.probe_root_read_only(self.roots[0])
        self.assertTrue(probed.is_file())
        self.assertEqual(before, hashlib.sha256(target.read_bytes()).hexdigest())

    def test_cli_returns_two_for_a_verified_source_mismatch(self) -> None:
        snapshot = self.cache / "before.json"
        arguments = ["snapshot"]
        for root in self.roots:
            arguments.extend(("--root", str(root)))
        arguments.extend(("--output", str(snapshot)))
        self.assertEqual(source_integrity.main(arguments), 0)
        self.assertEqual(source_integrity.main(["verify", "--snapshot", str(snapshot)]), 0)

        target = self.roots[2] / "meta" / "info.json"
        target.write_text("changed", encoding="utf-8")
        self.assertEqual(source_integrity.main(["verify", "--snapshot", str(snapshot)]), 2)


class RunnerTests(unittest.TestCase):
    def test_cache_inside_source_is_rejected_without_creating_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = _make_dataset(Path(temporary), "alpha")
            forbidden = dataset / "derived-cache"
            result = subprocess.run(
                [
                    "bash",
                    str(RUNNER),
                    "--dataset-root",
                    str(dataset),
                    "--cache-root",
                    str(forbidden),
                    "--prepare-only",
                ],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("cache must be outside dataset roots", result.stderr)
            self.assertFalse(forbidden.exists())

    def test_prepare_only_uses_read_only_binds_and_verifies_sources(self) -> None:
        bwrap = shutil.which("bwrap")
        if not bwrap:
            self.skipTest("bubblewrap is not installed")
        probe = subprocess.run(
            [bwrap, "--die-with-parent", "--unshare-net", "--bind", "/", "/", "--", "true"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            self.skipTest(f"bubblewrap unavailable in this environment: {probe.stderr.strip()}")

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            roots = [_make_dataset(base, name) for name in ("alpha", "beta", "gamma")]
            before = {
                path: hashlib.sha256(path.read_bytes()).hexdigest()
                for root in roots
                for path in root.rglob("*")
                if path.is_file()
            }
            cache = base / "cache"
            prepare = base / "fake_prepare.py"
            prepare.write_text(
                """\
import argparse, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--dataset-root', action='append', required=True)
p.add_argument('--cache-root', required=True)
p.add_argument('--catalog-out', type=Path, required=True)
a = p.parse_args()
with open(os.devnull, 'wb') as sink:
    sink.write(b'')
a.catalog_out.parent.mkdir(parents=True, exist_ok=True)
a.catalog_out.write_text(json.dumps({'roots': a.dataset_root}), encoding='utf-8')
""",
                encoding="utf-8",
            )

            command = [
                "bash",
                str(RUNNER),
                "--dataset-root",
                str(base),
                "--cache-root",
                str(cache),
                "--prepare-only",
            ]
            environment = os.environ.copy()
            environment.update(
                {
                    "BWRAP_BIN": bwrap,
                    "PREPARE_SCRIPT": str(prepare),
                    "PYTHON_BIN": sys.executable,
                }
            )
            result = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("EROFS verified", result.stdout)
            self.assertIn("VERIFIED", result.stdout)
            catalogs = list((cache / "sessions").glob("session.*/catalog.json"))
            self.assertEqual(len(catalogs), 1)
            catalog = json.loads(catalogs[0].read_text(encoding="utf-8"))
            self.assertEqual(catalog["roots"], sorted(str(root.resolve()) for root in roots))

            after = {
                path: hashlib.sha256(path.read_bytes()).hexdigest()
                for root in roots
                for path in root.rglob("*")
                if path.is_file()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
