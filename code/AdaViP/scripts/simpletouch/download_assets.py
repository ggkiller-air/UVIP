"""Download pinned public teachers and T3 with resumable files on shared storage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

REVISION = "cc81ca3776e062ab0d3310ba971f56ddf454cbe0"
T3_REVISION = "e1a16123575eb26e789cf0129ced6f3ba081f2ed"
TASKS = ("insert_hole", "insert_tube", "lift_bottle", "lift_can", "pull_out_key", "put_bottle_in_shelf")


def verify_payload(path, metadata):
    """Check the published size and LFS digest before accepting a payload."""
    expected_size = metadata.get("size")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(f"Size mismatch: {path}")
    expected_hash = metadata.get("lfs", {}).get("sha256")
    if expected_hash:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"SHA256 mismatch: {path}")


def fetch(url, destination, metadata):
    destination = Path(destination)
    if destination.is_file():
        verify_payload(destination, metadata)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    print(f"downloading {destination} from offset {temporary.stat().st_size if temporary.exists() else 0}", flush=True)
    if not temporary.exists() or temporary.stat().st_size != metadata.get("size"):
        subprocess.run(["curl", "--fail", "--location", "--retry", "12", "--retry-all-errors",
                    "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
                    "--continue-at", "-", "--silent", "--show-error", "--output", str(temporary), url], check=True)
    verify_payload(temporary, metadata)
    temporary.replace(destination)
    print(f"downloaded {destination} ({destination.stat().st_size} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--xet", action="store_true")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--direct", action="store_true", help="Disable proxy variables for this downloader only")
    args = parser.parse_args()
    root = args.root
    endpoint = args.endpoint.rstrip("/")
    if args.direct:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(key, None)
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    os.environ["HF_ENDPOINT"] = endpoint
    t3_revision = T3_REVISION
    def manifest(repo_type, repo, revision):
        url = f"{endpoint}/api/{repo_type}/{repo}/revision/{revision}?blobs=true"
        data = json.loads(subprocess.check_output([
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--retry", "4", "--connect-timeout", "30", "--max-time", "120", url,
        ]))
        if data["sha"] != revision:
            raise ValueError(f"Revision mismatch for {repo}")
        return {item["rfilename"]: item for item in data["siblings"]}
    model_files = manifest("models", "cyang203912/SimpleTouch", REVISION)
    t3_files = manifest("datasets", "alanz-mit/FoundationTactile", t3_revision)
    print(f"Downloader PID={os.getpid()} endpoint={endpoint} direct={args.direct}", flush=True)
    jobs = []
    for task in TASKS:
        for name in ("config.yaml", "norm_stats.json", "_SUCCESS", "actor/model_state_dict/full_weights.pt"):
            rel = f"{task}/global_step_20000/{name}"
            jobs.append((f"{endpoint}/cyang203912/SimpleTouch/resolve/{REVISION}/{rel}?download=true", root/rel, model_files[rel]))
    for name in ("models/t3_large/trunk.pth", "models/t3_large/encoders/mini.pth"):
        jobs.append((f"{endpoint}/datasets/alanz-mit/FoundationTactile/resolve/{t3_revision}/{name}?download=true", root/"t3"/name, t3_files[name]))
    if args.xet:
        # This shared filesystem returns ENOLCK for flock. Use exclusive file
        # creation in a distinct lock namespace, within this single downloader.
        from filelock import SoftFileLock
        import huggingface_hub.utils._fixes as fixes
        from huggingface_hub import snapshot_download
        class DownloadLock(SoftFileLock):
            def __init__(self, lock_file, *a, **kw):
                super().__init__(str(lock_file)+".uvip-soft", *a, **kw)
        fixes.FileLock = DownloadLock
        snapshot_download("cyang203912/SimpleTouch", revision=REVISION, local_dir=root,
                          allow_patterns=["*/global_step_20000/config.yaml", "*/global_step_20000/norm_stats.json",
                                          "*/global_step_20000/_SUCCESS"], max_workers=3)
        snapshot_download("alanz-mit/FoundationTactile", repo_type="dataset", revision=t3_revision,
                          local_dir=root/"t3", allow_patterns=["models/t3_large/trunk.pth", "models/t3_large/encoders/mini.pth"], max_workers=2)
        snapshot_download("cyang203912/SimpleTouch", revision=REVISION, local_dir=root,
                          allow_patterns=["*/global_step_20000/actor/model_state_dict/full_weights.pt"], max_workers=3)
        for _, path, metadata in jobs:
            verify_payload(path, metadata)
    else:
        jobs.sort(key=lambda item: (item[1].suffix in (".pt", ".pth"), item[1].suffix == ".pt"))
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: fetch(*job), jobs))
    # All teacher payloads must pass the upstream completion-marker hashes.
    from scripts.simpletouch.checkpoint import validate_checkpoint_completion, INFERENCE_REQUIRED_PATHS
    for task in TASKS:
        validate_checkpoint_completion(root/task/"global_step_20000",
                                       required_paths=set(INFERENCE_REQUIRED_PATHS), verify_mode="full")
    receipt = root/"DOWNLOAD_COMPLETE.json.tmp"
    receipt.write_text(json.dumps({
        "repository": "cyang203912/SimpleTouch", "revision": REVISION,
        "t3_repository": "alanz-mit/FoundationTactile", "t3_revision": t3_revision,
        "endpoint": endpoint, "lfs_sha256_verified": True,
    }, indent=2)+"\n")
    receipt.replace(root/"DOWNLOAD_COMPLETE.json")
    print("All six teachers validated", flush=True)


if __name__ == "__main__":
    main()
