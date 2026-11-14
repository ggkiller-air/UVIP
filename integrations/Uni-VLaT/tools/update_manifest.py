"""Refresh release hashes after reviewing and staging source changes."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest_path = ROOT / "SOURCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    previous = {row["path"]: row for row in manifest["files"]}
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    rows = []
    checksums = {}
    for name in sorted(filter(None, tracked)):
        if name in {"SHA256SUMS", "SOURCE_MANIFEST.json"}:
            continue
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular source file: {name}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        row = dict(path=name, sha256=digest, bytes=len(data))
        old = previous.get(name)
        if old and ("source_sha256" in old or old["sha256"] != digest):
            row["source_sha256"] = old.get("source_sha256", old["sha256"])
        rows.append(row)
        checksums[name] = digest
    manifest["files"] = rows
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    checksums["SOURCE_MANIFEST.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (ROOT / "SHA256SUMS").write_text("".join(f"{value}  {name}\n" for name, value in sorted(checksums.items())))


if __name__ == "__main__":
    main()
