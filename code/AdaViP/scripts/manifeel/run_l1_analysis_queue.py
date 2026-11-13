#!/usr/bin/env python3
"""Persistent priority queue for the frozen ManiFeel L1 analysis protocol."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process_stat(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None


def alive(job):
    stat = process_stat(job.get("pid", 0))
    return bool(stat and stat[0] != "Z" and stat[19] == job.get("start_ticks"))


def build_jobs(out, cfg):
    first = json.loads((out / "preflight_job.json").read_text())
    jobs = [first]
    for task in cfg["tasks"][1:]:
        jobs.append(dict(id=f"calibration_{task}", task=task, mode="full", seed=cfg["calibration_seed"],
                         calibration=True, priority=-1, state="pending", attempt=0))
    for mode in cfg["modes"]:
        for seed in cfg["evaluation_seeds"]:
            for task in cfg["tasks"]:
                jobs.append(dict(id=f"{task}_{seed}_{mode}", task=task, mode=mode, seed=seed,
                                 calibration=False, priority=cfg["priority"][mode], state="pending", attempt=0))
    return sorted(jobs, key=lambda x: x["priority"])


def dependencies(job, lookup):
    if job["calibration"]:
        return []
    result = [lookup[f"calibration_{job['task']}"]]
    if job["mode"] != "full":
        result.append(lookup[f"{job['task']}_{job['seed']}_full"])
    return result


def result(job, cfg):
    directory = Path(job["output"])
    complete = directory / "ANALYSIS_COMPLETE.json"
    if not complete.exists():
        return None
    probe = json.loads(complete.read_text())
    evaluation = json.loads((directory / "evaluation.json").read_text())
    metrics = json.loads((directory / "rollout_metrics.json").read_text())
    assert evaluation["checkpoint"] == cfg["checkpoint"]
    assert evaluation["checkpoint_metadata"]["weights"] == "ema"
    assert evaluation["checkpoint_metadata"]["global_step"] == 400 * 2040
    assert evaluation["n_test"] == cfg["n_test"] and evaluation["max_steps"] == cfg["max_steps"]
    assert evaluation["test_start_seed"] == evaluation["policy_seed"] == job["seed"]
    assert evaluation["task_id"] == job["task"] and probe["mode"] == job["mode"]
    assert probe["audit"]["native_conditioning_bitwise_equal"]
    assert probe["checks"]["intervention_verified"] and probe["checks"]["finite"]
    assert probe["checks"]["attention_sum_error"] < 1e-5
    assert metrics["metric_disagreements"] == 0 and not metrics["any_timeout"]
    assert metrics["n_envs"] == cfg["n_test"] and metrics["executed_steps"] == cfg["max_steps"]
    assert math.isclose(evaluation["test/mean_score"], metrics["successes"] / cfg["n_test"], abs_tol=1e-6)
    if not job["calibration"] and job["mode"] != "full":
        pair = json.loads((directory / "initial_pair_audit.json").read_text())
        assert pair["bitwise_equal"] and pair["n_envs"] == cfg["n_test"]
    if job["calibration"]:
        assert (directory / "calibration.npz").exists()
    return dict(successes=metrics["successes"], episodes=metrics["n_envs"],
                outcomes=metrics["per_environment_success"], source=str(directory))


def launch(job, gpu, out, cfg, lookup):
    directory = out / "runs" / f"{job['id']}_attempt{job['attempt']}"
    log = out / "logs" / f"{job['id']}_attempt{job['attempt']}.log"
    command = ["bash", str(Path(cfg["source"]) / "scripts/manifeel/eval_l1_analysis.sh"),
               "--analysis-mode", job["mode"], "--checkpoint", cfg["checkpoint"],
               "--output-dir", str(directory), "--task-embedding-path", cfg["task_embedding_path"],
               "--device", f"cuda:{gpu}", "--weights", "ema", "--task-id", job["task"],
               "--n-test", str(cfg["n_test"]), "--n-test-vis", "0", "--max-steps", str(cfg["max_steps"]),
               "--test-start-seed", str(job["seed"]), "--policy-seed", str(job["seed"]), "--paired-audit"]
    if job["calibration"]:
        command.append("--make-calibration")
    elif job["mode"] != "full":
        reference = lookup[f"{job['task']}_{job['seed']}_full"]
        command.extend(["--initial-reference", reference["output"]])
    if "mean" in job["mode"]:
        calibration = lookup[f"calibration_{job['task']}"]
        command.extend(["--calibration", str(Path(calibration["output"]) / "calibration.npz")])
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env)
    job.update(state="running", gpu=gpu, pid=process.pid, start_ticks=process_stat(process.pid)[19],
               started_at=time.time(), output=str(directory), log=str(log), command=command)
    for key in ("last_progress", "steps", "termination_at", "termination_reason"):
        job.pop(key, None)
    print("START", job["id"], gpu, process.pid, flush=True)


def stop(job, reason):
    if not alive(job):
        return
    cmd = Path(f"/proc/{job['pid']}/cmdline").read_bytes()
    assert b"eval_l1_analysis" in cmd and b"manifeel_l1_analysis_20261109" in cmd
    assert os.getpgid(job["pid"]) == job["pid"]
    if "termination_at" not in job:
        job.update(termination_at=time.time(), termination_reason=reason)
        os.killpg(job["pid"], signal.SIGTERM)
    elif time.time() - job["termination_at"] > 20:
        os.killpg(job["pid"], signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = args.root
    cfg = json.loads((out / "protocol.json").read_text())
    lock = (out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = json.loads((out / "jobs.json").read_text()) if (out / "jobs.json").exists() else build_jobs(out, cfg)
    lookup = {job["id"]: job for job in jobs}
    report_fingerprint = None
    children = []
    while True:
        for job in jobs:
            if job["state"] != "running":
                continue
            if not alive(job):
                try:
                    completed = result(job, cfg)
                except Exception as exc:
                    job.update(state="failed", error=f"Result audit failed: {exc!r}")
                    print("AUDIT_FAILED", job["id"], repr(exc), flush=True)
                    continue
                if completed is not None:
                    job.update(state="completed", result=completed, finished_at=time.time())
                    print("COMPLETE", job["id"], completed["successes"], flush=True)
                else:
                    log = Path(job["log"]).read_text(errors="replace")
                    scientific_failure = any(token in log for token in (
                        "Initial simulator state differs", "Initial per-environment sensor observations differ",
                        "Trace hooks changed native conditioning", "AssertionError", "Nonfinite analysis traces"))
                    job.setdefault("history", []).append({k: job.get(k) for k in ("attempt", "output", "log", "pid")})
                    if scientific_failure or job["attempt"] >= 1:
                        job.update(state="failed", error="Incomplete run; see retained log")
                    else:
                        job.update(state="pending", attempt=job["attempt"] + 1)
                    print("EXIT", job["id"], job["state"], flush=True)
                continue
            progress = Path(job["output"]) / "progress.json"
            if progress.exists():
                try:
                    heartbeat = json.loads(progress.read_text())
                    if heartbeat["steps"] != job.get("steps"):
                        job.update(steps=heartbeat["steps"], last_progress=time.time())
                except json.JSONDecodeError:
                    pass
            elapsed = time.time() - job["started_at"]
            idle = time.time() - job.get("last_progress", job["started_at"])
            threshold = cfg["watchdog"]["progress_seconds" if job.get("steps", 0) else "startup_seconds"]
            if job.get("termination_at") or idle > threshold or elapsed > cfg["watchdog"]["runtime_seconds"]:
                stop(job, "Owned worker exceeded progress/runtime watchdog")
        for job in jobs:
            if job["state"] == "pending" and any(d["state"] in ("failed", "blocked") for d in dependencies(job, lookup)):
                job.update(state="blocked", error="Required reference or calibration failed")
        if jobs[0]["state"] in ("failed", "blocked"):
            for job in jobs:
                if job["state"] == "pending":
                    job.update(state="blocked", error="First actual preflight failed")
        if jobs[0]["state"] == "completed":
            busy = {j["gpu"] for j in jobs if j["state"] == "running"}
            rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
            for line in rows.splitlines():
                gpu, used, util = map(int, line.split(","))
                if gpu not in cfg["allowed_gpus"] or gpu in busy or used > 500 or util > 5 or len(busy) >= cfg["max_workers"]:
                    continue
                job = next((j for j in jobs if j["state"] == "pending" and
                            all(d["state"] == "completed" for d in dependencies(j, lookup))), None)
                if job is not None:
                    launch(job, gpu, out, cfg, lookup)
                    busy.add(gpu)
        atomic(out / "jobs.json", jobs)
        finished = all(j["state"] in ("completed", "failed", "blocked") for j in jobs)
        status = dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      state="complete" if finished and all(j["state"] == "completed" for j in jobs) else "finished_with_errors" if finished else "running",
                      completed_jobs=sum(j["state"] == "completed" for j in jobs), total_jobs=len(jobs),
                      completed_rollouts=sum(j.get("result", {}).get("episodes", 0) for j in jobs), total_rollouts=cfg["total_rollouts"],
                      active=[{k: j.get(k) for k in ("id", "gpu", "pid", "steps")} for j in jobs if j["state"] == "running"],
                      failed=[j["id"] for j in jobs if j["state"] in ("failed", "blocked")])
        atomic(out / "status.json", status)
        fingerprint = [(j["id"], j["state"]) for j in jobs]
        if fingerprint != report_fingerprint:
            report_fingerprint = fingerprint
            with (out / "report.log").open("a") as stream:
                process = subprocess.Popen(["/public/home/wangzihao/.local/miniforge3/envs/manifeel/bin/python",
                                            str(out / "report.py"), "--root", str(out)],
                                           stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"))
                process.wait(timeout=180)
                if process.returncode:
                    print("REPORT_ERROR", process.returncode, flush=True)
        # Reap subprocesses launched by this coordinator; adopted preflight is checked via /proc.
        while True:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    break
            except ChildProcessError:
                break
        if finished:
            atomic(out / "COMPLETE.json", status)
            return
        time.sleep(15)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
