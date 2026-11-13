"""Evaluate the downloaded multitask DP using idle GPUs and the server evaluator."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

from eval_hypernet_available_gpus import available_gpus, memory_headroom
from eval_hypernet_suite import ROOT, checksum, refresh_progress, terminate, timestamp, write_report

TASKS = (
    "insert_HDMI", "put_bottle_in_shelf", "lift_bottle", "pull_out_key",
    "grasp_classify", "lift_can", "insert_hole", "insert_tube",
)


def save(output, report):
    write_report(output / "summary.json", report)
    lines = [
        "# Multitask DP evaluation", "",
        f"- Status: {report['status']}; updated: {report['updated_at']}",
        f"- Checkpoint: `{report['checkpoint']}`; SHA256: `{report['checkpoint_sha256']}`",
        "- EMA weights, full sensors, FP32, 100 DDPM steps.",
        f"- Target: {report['episodes_per_task']} valid episodes per task; "
        f"progress: {report['total_completed_episodes']}/{len(report['results']) * report['episodes_per_task']}.",
        "- Reset/runtime errors are excluded; incomplete tasks are not scored as 0%.",
        "", "| Task | Status | Success / completed | GPU |",
        "| --- | --- | --- | --- |",
    ]
    for record in report["results"]:
        lines.append(f"| {record['task']} | {record['status']} | "
                     f"{record['successes']}/{record['completed_episodes']} | {record.get('physical_gpu', '—')} |")
    lines += ["", "## Artifacts", ""]
    for record in report["results"]:
        if record.get("simulator_log"):
            lines.append(f"- {record['task']}: `{record['simulator_log']}`")
        for directory in record.get("result_directories", []):
            lines.append(f"  - `{directory}`")
        if record.get("excluded_error_seeds"):
            lines.append(f"  - Excluded errors: {json.dumps(record['excluded_error_seeds'])}")
    temporary = output / "results.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "results.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=600)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--start-seed", type=int, default=1000000)
    parser.add_argument("--max-seed", type=int, default=1000099)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launch-spacing", type=int, default=90)
    parser.add_argument("--min-memory-headroom-gib", type=float, default=14)
    parser.add_argument("--max-consecutive-errors", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_seed - args.start_seed + 1 < args.episodes:
        parser.error("Invalid episode budget or seed range")
    os.chdir(ROOT)
    resource.setrlimit(resource.RLIMIT_NOFILE, (65535, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        parser.error("Refusing to overwrite an existing run")
    checkpoint = args.bundle.resolve() / "checkpoints" / f"epoch{args.epoch:04d}.ckpt"
    if not checkpoint.is_file():
        parser.error(f"Missing verified checkpoint: {checkpoint}")
    lock = (ROOT / ".runtime/multitask-dp-eval.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    report = dict(
        status="running", started_at=timestamp(), pid=os.getpid(),
        checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=checksum(checkpoint),
        episodes_per_task=args.episodes, start_seed=args.start_seed, max_seed=args.max_seed,
        weights="ema", condition="full", source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={p: checksum(ROOT / p) for p in (
            "scripts/eval_policy.py", "policy/multitask_dp/deploy_policy.py",
            "policy/multitask_dp/model.py", "policy/multitask_dp/unet.py",
            "envs/_base_task.py", "envs/sensors/tactile.py")},
        results=[dict(task=t, status="pending", successes=0, completed_episodes=0,
                      success_rate_percent=None) for t in args.tasks],
    )
    (output / "scheduler.pid").write_text(str(os.getpid()) + "\n")
    pending = list(report["results"])
    workers = {}
    last_launch = 0
    cpu_pool = sorted(os.sched_getaffinity(0))
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        while pending or workers:
            for gpu, worker in list(workers.items()):
                record, process = worker["record"], worker["process"]
                refresh_progress(record, worker["root"], worker["previous"], worker["log"])
                elapsed = time.monotonic() - worker["started"]
                record["elapsed_seconds"] = round(elapsed, 1)
                errors = record.get("excluded_error_seeds", [])
                reason = None
                if elapsed > 18 * 3600:
                    reason = "task_timeout"
                elif time.time() - worker["log"].stat().st_mtime > 900:
                    reason = "progress_timeout"
                elif len(errors) >= args.max_consecutive_errors and record["completed_episodes"] == 0:
                    reason = "initialization_or_runtime_errors"
                elif record.get("final_result_logged") and process.poll() is None:
                    worker.setdefault("final_at", time.monotonic())
                    if time.monotonic() - worker["final_at"] > 60:
                        reason = "shutdown_timeout_after_results"
                if reason:
                    terminate(process)
                if process.poll() is not None:
                    refresh_progress(record, worker["root"], worker["previous"], worker["log"])
                    record.update(exit_code=process.returncode, finished_at=timestamp())
                    complete = record["completed_episodes"] == args.episodes and record.get("final_result_logged")
                    record["status"] = "completed" if complete else reason or "evaluation_incomplete"
                    if reason:
                        record["termination_reason"] = reason
                    worker["stream"].close()
                    print(timestamp(), "FINISH", record["task"], record["status"],
                          record["successes"], "/", record["completed_episodes"], flush=True)
                    del workers[gpu]
            disk = os.statvfs(ROOT)
            if disk.f_bavail * disk.f_frsize < 100 * 1024**3:
                raise RuntimeError("Less than 100 GiB disk free")
            if pending and time.monotonic() - last_launch >= args.launch_spacing:
                free = [gpu for gpu in available_gpus() if gpu not in workers]
                if free and memory_headroom() >= args.min_memory_headroom_gib * 1024**3:
                    gpu = free[0]
                    record = pending.pop(0)
                    task = record["task"]
                    logfile = output / f"{task}-simulator.log"
                    root = ROOT / "eval_result/multitask_dp" / task / "deploy"
                    previous = set(root.glob("*/log.log"))
                    environment = os.environ.copy()
                    environment.update(
                        UNIVTAC_DP_BUNDLE=str(args.bundle.resolve()), UNIVTAC_DP_EPOCH=str(args.epoch),
                        UNIVTAC_DP_WEIGHTS="ema", UNIVTAC_DP_CONDITION="full",
                        UNIVTAC_NUM_THREADS="1", UNIVTAC_SIM_THREADS="8", PYTHONUNBUFFERED="1",
                        PYTHONPATH=str(ROOT / ".runtime/multitask-dp-deps") + ":" + str(ROOT),
                    )
                    for key in ("CUDA_VISIBLE_DEVICES", "TRAIN_CONFIG", "EP_NUM",
                                "UNIVTAC_DP_CHECKPOINT", "UNIVTAC_DP_DEVICE"):
                        environment.pop(key, None)
                    command = ["bash", "scripts/server_eval.sh", str(gpu), task, "demo",
                               "multitask_dp/deploy", "--total_num", str(args.episodes),
                               "--start_seed", str(args.start_seed), "--max_seed", str(args.max_seed)]
                    assigned = {core for w in workers.values() for core in w["cores"]}
                    cores = [core for core in cpu_pool if core not in assigned][:8]
                    if not cores:
                        cores = cpu_pool[:8]
                    command = ["taskset", "-c", ",".join(map(str, cores)), *command]
                    stream = logfile.open("w")
                    process = subprocess.Popen(command, env=environment, stdout=stream,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    record.update(status="running", physical_gpu=gpu, simulator_pid=process.pid,
                                  started_at=timestamp(), simulator_log=str(logfile.relative_to(ROOT)),
                                  command=command)
                    workers[gpu] = dict(record=record, process=process, stream=stream, log=logfile,
                                        root=root, previous=previous, started=time.monotonic(), cores=cores)
                    last_launch = time.monotonic()
                    print(timestamp(), "START", task, "GPU", gpu, flush=True)
            save(output, report)
            if workers or pending:
                time.sleep(15)
        report["status"] = "completed" if all(r["status"] == "completed" for r in report["results"]) else "completed_with_errors"
    except BaseException as error:
        report.update(status="interrupted", error=repr(error))
        for worker in workers.values():
            terminate(worker["process"])
            refresh_progress(worker["record"], worker["root"], worker["previous"], worker["log"])
            worker["record"]["status"] = "interrupted"
        raise
    finally:
        report["finished_at"] = timestamp()
        save(output, report)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
