"""Submit independent eight-task jobs as Slurm accepts more work."""
from __future__ import annotations

import argparse
import json
import fcntl
import subprocess
import time
from pathlib import Path

from adavip.manifeel.utility_label_store import atomic_json
from scripts.manifeel.submit_partition_job import common_time_limit


STAGES = (
    ('smoke', None), ('reference', 'smoke'), ('drop05', 'reference'),
    ('continue', 'reference'), ('B', 'reference'), ('D', 'reference'),
    ('A', 'drop05'), ('C', 'drop05'),
)


def completion_file(root, task, stage):
    """Use the task's committed artifact once its old Slurm record expires."""
    if stage == 'reference':
        return root / task / 'contract.json'
    return root / task / stage / ('PASS.json' if stage == 'smoke' else 'COMPLETE.json')


def submit(root: Path, watch: bool) -> None:
    """Retry quota-limited submissions and keep one receipt per accepted job."""
    registry = root / 'submissions.json'
    records = json.loads(registry.read_text()) if registry.exists() else {}
    tasks = json.loads((root / 'evidence/native_inputs.json').read_text())
    total = len(tasks) * len(STAGES)
    limit, _ = common_time_limit()
    script = root / 'source/slurm/manifeel/drop05_task.sbatch'
    while len(records) < total:
        limited = {}
        for stage, upstream in STAGES:
            debug = stage in ('smoke', 'drop05')
            account = 'overload' if debug else 'yangyc'
            for task in tasks:
                key = f'{task}/{stage}'
                if key in records or account in limited:
                    continue
                dependency = None
                if upstream and not completion_file(root, task, upstream).is_file():
                    parent = records.get(f'{task}/{upstream}')
                    if parent is None:
                        continue
                    dependency = parent['id']
                out = root / key
                out.mkdir(parents=True, exist_ok=True)
                command = ['sbatch', '--parsable', '--account=' + account,
                           '--qos=' + ('overload' if debug else 'user_wangzihao'),
                           '--time=' + ('01:00:00' if stage == 'smoke' else limit),
                           f'--job-name=mf05_{task}_{stage}', f'--output={out}/slurm-%j.log']
                if dependency:
                    command.append(f'--dependency=afterok:{dependency}')
                command.extend([str(script), str(root), task, stage])
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode:
                    if 'MaxSubmit' in result.stderr or 'submit limit' in result.stderr.lower():
                        limited[account] = result.stderr.strip()
                        continue
                    raise RuntimeError(f'sbatch rejected {key}: {result.stderr.strip()}')
                job = result.stdout.strip().split(';')[0]
                if not job.isdigit():
                    raise RuntimeError(result.stdout)
                records[key] = {'id': job, 'afterok': dependency, 'command': command}
                atomic_json(registry, records)
                print(key, job, flush=True)
        atomic_json(root / 'dispatch_status.json', {'accepted': len(records), 'total': total,
                    'deferred': [f'{t}/{s}' for s, _ in STAGES for t in tasks if f'{t}/{s}' not in records],
                    'limits': limited, 'updated': time.time()})
        if not watch or len(records) == total:
            return
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    experiment = args.root.resolve()
    with (experiment / 'runtime/dispatch.flock').open('a') as lock:
        flags = fcntl.LOCK_EX if args.watch else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            parser.exit(message='Another submitter is active.\n')
        submit(experiment, args.watch)
