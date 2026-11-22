"""Freeze six independent task configurations and immutable training sources."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import importlib.metadata
import platform

TASKS = ("insert_hole", "insert_tube", "lift_bottle", "lift_can", "pull_out_key", "put_bottle_in_shelf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--teachers", type=Path, default=Path("/public/home/wangzihao/checkpoints/simpletouch"))
    parser.add_argument("--data", type=Path, default=Path("/data/wangzihao/datasets/univtac/isaac45"))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parents[2]
    native = code/"third_party/simpletouch_native"
    source = root/"source"
    source.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache")
    shutil.copytree(code/"adavip", source/"adavip", ignore=ignore)
    shutil.copytree(code/"scripts/simpletouch", source/"scripts/simpletouch", ignore=ignore)
    (source/"tests").mkdir()
    shutil.copy2(code/"tests/test_simpletouch_uvip.py", source/"tests/test_simpletouch_uvip.py")
    (source/"scripts/manifeel").mkdir(parents=True)
    shutil.copy2(code/"scripts/manifeel/gpu_memory_floor.py", source/"scripts/manifeel/gpu_memory_floor.py")
    shutil.copytree(native, source/"native", ignore=ignore)
    versions = {name:importlib.metadata.version(name) for name in (
        "torch", "torchvision", "timm", "numpy", "sentencepiece", "h5py", "omegaconf")}
    versions["python"] = platform.python_version()
    (source/"environment_versions.json").write_text(json.dumps(versions,indent=2)+"\n")
    hashes = []
    for path in sorted(source.rglob("*")):
        if path.is_file():
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+str(path.relative_to(source)))
    manifest = "\n".join(hashes)+"\n"
    (source/"source.sha256").write_text(manifest)
    identity = hashlib.sha256(manifest.encode()).hexdigest()
    for task in TASKS:
        data = root/"data"/task
        data.mkdir(parents=True)
        (data/"clean").symlink_to((args.data/task/"hdf5").resolve(), target_is_directory=True)
    runs = []
    for task in TASKS:
        output = root/"tasks"/task
        output.mkdir(parents=True)
        config = dict(task=task, output=str(output), source_id=identity,
                      teacher=str(args.teachers/task/"global_step_20000"),
                      t3_path=str(args.teachers/"t3/models/t3_large"),
                      tokenizer="/public/home/wangzihao/.cache/openpi/big_vision/paligemma_tokenizer.model",
                      data_root=str(root/"data"), future_cache=str(root/"future_cache"),
                      seed=42, lora_rank=16, utility_k=8, score_batch_size=4,
                      batch_size=64, micro_batch_size=2, predictor_warmup_epochs=1,
                      action_updates=20000, utility_loss_weight=.05, ema_decay=.99,
                      log_every=20, save_every=100, periodic_every=1000,
                      archive=f"/data/wangzihao/archives/simpletouch_uvip/{root.name}/{task}")
        path = output/"config.json"
        path.write_text(json.dumps(config, indent=2)+"\n")
        runs.append(dict(task=task, config=str(path), output=str(output)))
    registry = dict(source=str(source), source_id=identity, runs=runs,
                    native_revision=subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip(),
                    teacher_revision="cc81ca3776e062ab0d3310ba971f56ddf454cbe0")
    (root/"registry.json").write_text(json.dumps(registry, indent=2)+"\n")
    print(root/"registry.json")


if __name__ == "__main__":
    main()
