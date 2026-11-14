"""Download pinned RDT/CogACT assets and verify upstream hashes."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path


ASSETS = {
    "rdt-1b": ("robotics-diffusion-transformer/rdt-1b",
               "eb09036cc64ca4945051acbd1bd581d30a1d7711", ["config.json", "pytorch_model.bin"]),
    "t5-v1_1-xxl": ("google/t5-v1_1-xxl",
                    "3db67ab1af984cf10548a73467f0e5bca2aaaeb2", ["*.json", "*.model", "pytorch_model.bin"]),
    "siglip-so400m-patch14-384": ("google/siglip-so400m-patch14-384",
                                "9fdffc58afc957d1a03a25b10dba0329ab15c2a3", ["*.json", "*.model", "*.safetensors"]),
    "CogACT-Base": ("CogACT/CogACT-Base",
                    "6550bf0992f162fc5d74f14ffee30771a9433363", ["config.json", "dataset_statistics.json", "checkpoints/*.pt"]),
    "cogact-tokenizer-openvla": ("openvla/openvla-7b",
                                "47a0ec7fc4ec123775a391911046cf33cf9ed83f",
                                ["config.json", "tokenizer*", "special_tokens_map.json", "added_tokens.json"]),
}


def download(name, models):
    from huggingface_hub import HfApi, snapshot_download

    repo, revision, patterns = ASSETS[name]
    destination = models / name
    marker = destination / "VERIFIED_ASSETS.json"
    if marker.exists():
        marker.unlink()
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    entries = [f for f in info.siblings if any(fnmatch.fnmatchcase(f.rfilename, p) for p in patterns)]
    if not entries or info.sha != revision:
        raise ValueError("Missing or unexpected upstream revision")
    snapshot_download(repo_id=repo, revision=revision, local_dir=destination,
                      allow_patterns=patterns, max_workers=2)
    record = dict(repo=repo, revision=revision, files={})
    for entry in entries:
        path = destination / entry.rfilename
        size = path.stat().st_size
        if size != entry.size:
            raise ValueError(f"Size mismatch: {entry.rfilename}")
        sha256 = hashlib.sha256()
        git_sha1 = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                sha256.update(block)
                git_sha1.update(block)
        if entry.lfs:
            if sha256.hexdigest() != entry.lfs.sha256:
                raise ValueError(f"SHA-256 mismatch: {entry.rfilename}")
        elif git_sha1.hexdigest() != entry.blob_id:
            raise ValueError(f"Git object mismatch: {entry.rfilename}")
        record["files"][entry.rfilename] = dict(bytes=size, sha256=sha256.hexdigest())
    if name == "cogact-tokenizer-openvla":
        cfg = json.loads((destination / "config.json").read_text())["text_config"]
        if (cfg["model_type"], cfg["vocab_size"], cfg["pad_token_id"]) != ("llama", 32064, 32000):
            raise ValueError("Unexpected tokenizer architecture")
    marker.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {name}: {len(entries)} files at {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--asset", choices=ASSETS, required=True, action="append")
    args = parser.parse_args()
    for asset in args.asset:
        download(asset, args.models)
