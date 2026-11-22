"""Maintain an administrator-requested VRAM floor without training computation."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

CHUNK = 256 * 1024 ** 2
HEADROOM = 8 * 1024 ** 3


def desired_chunks(total: int, free: int, held: int, fraction: float) -> int:
    """Fill only the shortfall, retaining at least eight GiB of free memory."""
    other = max(0, total - free - held)
    needed = max(0, math.ceil((total * fraction - other) / CHUNK))
    affordable = max(0, (free + held - HEADROOM) // CHUNK)
    return min(needed, affordable)


def record(output: Path, event: str, **fields) -> None:
    """Publish current status atomically and append it to stdout."""
    data = {"event": event, "timestamp": time.time(), "pid": os.getpid(), **fields}
    pending = output / "status.json.tmp"
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(output / "status.json")
    print(json.dumps(data), flush=True)


def hold(args, stopping: threading.Event) -> None:
    """Hold zero-filled byte tensors on only the allocation's visible devices."""
    import torch

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("A Slurm GPU allocation is required")
    if torch.cuda.device_count() != args.expected_devices:
        raise RuntimeError("CUDA device count does not match the authorized allocation")
    chunks = [[] for _ in range(args.expected_devices)]
    try:
        while not stopping.is_set():
            if args.parent_pid is not None and os.getppid() != args.parent_pid:
                break
            devices = []
            for index, allocations in enumerate(chunks):
                with torch.cuda.device(index):
                    free, total = torch.cuda.mem_get_info()
                    count = desired_chunks(total, free, len(allocations) * CHUNK, args.fraction)
                    # Hysteresis avoids resizing buffers for small training fluctuations.
                    shrink = total - free > total * (args.fraction + .02) or free < HEADROOM
                    if shrink and count < len(allocations):
                        del allocations[count:]
                        torch.cuda.empty_cache()
                    while len(allocations) < count and not stopping.is_set():
                        free, _ = torch.cuda.mem_get_info()
                        if free < CHUNK + HEADROOM:
                            break
                        try:
                            allocation = torch.empty(CHUNK, dtype=torch.uint8, device=index)
                            allocation.zero_()
                            allocations.append(allocation)
                            del allocation
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            break
                    torch.cuda.synchronize()
                    free, total = torch.cuda.mem_get_info()
                    devices.append({"device": index, "total_bytes": total,
                                    "used_bytes": total - free,
                                    "used_fraction": (total - free) / total,
                                    "buffer_bytes": len(allocations) * CHUNK})
            record(args.output, "memory_floor", job_id=os.environ["SLURM_JOB_ID"], devices=devices)
            stopping.wait(args.interval)
    finally:
        for index, allocations in enumerate(chunks):
            allocations.clear()
            with torch.cuda.device(index):
                torch.cuda.empty_cache()
        record(args.output, "released", job_id=os.environ["SLURM_JOB_ID"])


def supervise(args, stopping: threading.Event) -> None:
    """Reattach quiet holders to an explicit job list after Slurm requeues."""
    jobs = json.loads(args.manifest.read_text())
    processes = {}
    while not stopping.is_set():
        try:
            result = subprocess.run(
                ["squeue", "--user", str(os.getuid()), "--noheader", "--format=%i|%T"],
                check=True, capture_output=True, text=True, timeout=30)
            states = dict(line.strip().split("|", 1) for line in result.stdout.splitlines())
        except (subprocess.SubprocessError, OSError) as error:
            print(json.dumps({"event": "queue_retry", "error": str(error)}), flush=True)
            stopping.wait(args.interval)
            continue
        if not any(str(job["job_id"]) in states for job in jobs):
            return
        for job in jobs:
            job_id = str(job["job_id"])
            if states.get(job_id) != "RUNNING":
                continue
            if job_id in processes and processes[job_id].poll() is None:
                continue
            output = args.output / job_id
            output.mkdir(exist_ok=True)
            command = ["srun", f"--jobid={job_id}", "--overlap", "--exact", "--nodes=1",
                       "--ntasks=1", "--cpus-per-task=1", "--cpu-bind=none", "--immediate=15",
                       "--unbuffered", sys.executable, "-u", str(Path(__file__).resolve()),
                       "--output", str(output), "--expected-devices", str(job["gpus"]),
                       "--fraction", str(args.fraction), "--interval", str(args.interval)]
            with (output / "holder.log").open("a") as log:
                processes[job_id] = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            print(json.dumps({"event": "attached", "job_id": job_id,
                              "srun_pid": processes[job_id].pid}), flush=True)
        stopping.wait(args.interval)


def main() -> None:
    """Run either a job-local memory holder or its CPU-only requeue supervisor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expected-devices", type=int, default=1)
    parser.add_argument("--fraction", type=float, default=.16)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--lock-dir", type=Path,
                        help="Optional node-local lock directory when shared storage lacks flock")
    args = parser.parse_args()
    if not .15 < args.fraction <= .25 or args.interval < 1 or args.expected_devices < 1:
        parser.error("Require .15 < fraction <= .25, interval >= 1 and expected-devices >= 1")
    args.output.mkdir(parents=True, exist_ok=True)
    stopping = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stopping.set())
    lock_dir = args.lock_dir if args.lock_dir is not None else args.output
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "memory_floor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A memory-floor process already holds this lock", flush=True)
            return
        if args.manifest:
            supervise(args, stopping)
        else:
            hold(args, stopping)


if __name__ == "__main__":
    main()
