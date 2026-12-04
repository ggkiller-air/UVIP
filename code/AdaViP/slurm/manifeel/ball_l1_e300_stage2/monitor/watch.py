"""Follow the two E300 Slurm jobs and resume interrupted runs."""
import fcntl
import getpass
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ('attention_fresh', 'direct_teacher')
RETRY = {'FAILED', 'PREEMPTED', 'TIMEOUT', 'NODE_FAIL', 'OUT_OF_MEMORY',
         'BOOT_FAIL', 'REVOKED', 'DEADLINE', 'CANCELLED', 'COMPLETED'}


def command(*args):
    return subprocess.check_output(args, text=True, timeout=25).strip()


def publish(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(data + '\n')
    temporary.replace(path)


def check(mode, active):
    out = ROOT / mode
    jobfile = out / 'job.txt'
    job = jobfile.read_text().strip()
    name = 'bs_E300_' + mode
    matches = [(i, state) for i, n, state, wd in active if n == name and wd == str(ROOT)]
    if len(matches) > 1:
        return 'multiple active jobs: ' + str(matches), False
    if matches:
        current, state = matches[0]
        if current != job:
            publish(jobfile, current)
        return current + ' ' + state, False
    receipt = out / 'COMPLETE.json'
    if receipt.is_file():
        done = json.loads(receipt.read_text())
        if done.get('epoch') == 200 and (out / 'checkpoints/epoch200.ckpt').is_file():
            return job + ' complete E200', True
        return job + ' inconsistent completion receipt; check output', True
    rows = command('sacct', '-nXDP', '-j', job, '-o', 'JobIDRaw,State%50,ExitCode')
    states = [row.split('|')[1:3] for row in rows.splitlines() if row.split('|')[0] == job]
    if not states:
        return job + ' waiting for accounting', False
    state, code = states[-1]
    if state == f'CANCELLED by {os.getuid()}':
        return job + ' cancelled by owner', True
    if state.split()[0] not in RETRY:
        return job + ' ' + state, False
    new = command('sbatch', '--parsable', '--account=overload', '--qos=overload',
                  '--time-min=08:00:00', '--job-name=' + name, '--chdir=' + str(ROOT),
                  '--output=' + str(out / 'slurm-%j.log'), str(ROOT / 'run.sbatch'),
                  str(ROOT), mode).split(';')[0]
    if not new.isdigit():
        raise ValueError('Invalid Slurm submission receipt: ' + new)
    publish(jobfile, new)
    return f'{job} {state} {code}; resubmitted {new}', False


def main():
    monitor = ROOT / 'monitor'
    with (monitor / 'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = {}
        while True:
            now = datetime.now().astimezone().isoformat(timespec='seconds')
            try:
                rows = command('squeue', '-h', '-u', getpass.getuser(), '-o', '%i|%j|%T|%Z')
                active = [row.split('|', 3) for row in rows.splitlines()]
            except (OSError, subprocess.SubprocessError) as exc:
                print(now, 'squeue unavailable', exc, flush=True)
                time.sleep(15)
                continue
            statuses = {}
            finished = []
            for mode in MODES:
                try:
                    msg, stop = check(mode, active)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    msg, stop = 'retrying after: ' + str(exc), False
                statuses[mode] = msg
                finished.append(stop)
                if last.get(mode) != msg:
                    print(now, mode, msg, flush=True)
            publish(monitor / 'status.json', json.dumps({'at': now, 'jobs': statuses}, indent=2))
            if all(finished):
                return
            last = statuses
            time.sleep(15)


if __name__ == '__main__':
    main()
