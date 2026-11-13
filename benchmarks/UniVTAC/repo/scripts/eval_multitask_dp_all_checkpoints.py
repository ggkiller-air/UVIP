"""Evaluate every retained multitask-DP checkpoint and publish one live matrix."""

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
from eval_multitask_dp_available_gpus import TASKS

EPOCHS = (100, 200, 300, 400, 500, 600)


def display(record, episodes):
    if record['status'] == 'completed':
        return f"{record['successes']}/{episodes} ({record['successes'] / episodes:.0%})"
    if record['status'] == 'pending':
        return 'queued'
    return f"{record['status']} {record['successes']}/{record['completed_episodes']}"


def save(output, report):
    write_report(output / 'summary.json', report)
    by_key = {(r['epoch'], r['task']): r for r in report['results']}
    complete = sum(r['status'] == 'completed' for r in report['results'])
    lines = [
        '# Multitask DP: all checkpoints × all tasks', '',
        f"- Status: **{report['status']}**; updated: {report['updated_at']}",
        f"- Completed: **{report['total_completed_episodes']}/{report['target_rollouts']}** valid rollouts; "
        f"{complete}/{len(report['results'])} checkpoint–task cells finished.",
        '- Six checkpoints (epochs 100–600), eight tasks, ten valid rollouts per cell; 480 target rollouts.',
        '- EMA weights, all sensors, FP32, 100 DDPM inference steps; the same candidate seeds begin at 1000000.',
        '- `completed` cells have ten valid rollouts. Running and incomplete cells are not final scores.',
        f"- Epoch 600 reuses the finished run: `{report['reused_report']}`.", '',
        '| Task | 100 | 200 | 300 | 400 | 500 | 600 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for task in TASKS:
        cells = [display(by_key[epoch, task], report['episodes_per_task']) for epoch in EPOCHS]
        lines.append('| ' + task + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Per-checkpoint reports and logs', '']
    for epoch in EPOCHS:
        subdir = output / f'epoch{epoch:04d}'
        lines.append(f'- Epoch {epoch}: `{subdir.relative_to(ROOT)}/`' if epoch != 600
                     else f"- Epoch 600: `{Path(report['reused_report']).parent}/`")
    lines += ['', 'Detailed status, excluded seeds, result directories and checkpoint hashes: `summary.json`.', '']
    temporary = output / 'results.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(output / 'results.md')


def load_reused(report_path, episodes, manifest):
    previous = json.loads(report_path.read_text())
    if previous['status'] != 'completed' or previous['episodes_per_task'] != episodes:
        raise ValueError('Epoch-600 source report is not a complete matching evaluation')
    records = {r['task']: r for r in previous['results']}
    if set(records) != set(TASKS) or any(r['status'] != 'completed' or
                                        r['completed_episodes'] != episodes for r in records.values()):
        raise ValueError('Epoch-600 report lacks a completed ten-rollout task')
    relative = '20261020_MultitaskDP/checkpoints/epoch0600.ckpt'
    if previous['checkpoint_sha256'] != manifest[relative]['sha256']:
        raise ValueError('Epoch-600 source checkpoint differs from the downloaded bundle')
    return [dict(r, epoch=600, checkpoint_sha256=previous['checkpoint_sha256'],
                 reused_from=str(report_path.relative_to(ROOT))) for r in previous['results']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--reuse-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=1000000)
    parser.add_argument('--max-seed', type=int, default=1000099)
    parser.add_argument('--launch-spacing', type=int, default=90)
    parser.add_argument('--min-memory-headroom-gib', type=float, default=12)
    parser.add_argument('--min-free-disk-gib', type=int, default=30)
    args = parser.parse_args()
    if args.episodes != 10 or args.max_seed - args.start_seed + 1 < args.episodes:
        parser.error('This comparison requires ten valid rollouts and enough candidate seeds')
    os.chdir(ROOT)
    bundle = args.bundle.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        parser.error('Refusing to overwrite an existing all-checkpoint report')
    reuse_report = args.reuse_report.resolve()
    verification = json.loads((bundle / 'download-verification.json').read_text())
    if verification['verification'] != 'Each downloaded file verified against API SHA256 before atomic rename':
        raise ValueError('Bundle lacks the verified download inventory')
    manifest = verification['files']
    for epoch in EPOCHS:
        relative = f'20261020_MultitaskDP/checkpoints/epoch{epoch:04d}.ckpt'
        path = bundle / 'checkpoints' / f'epoch{epoch:04d}.ckpt'
        if relative not in manifest or path.stat().st_size != manifest[relative]['size']:
            raise ValueError(f'Missing or incomplete verified checkpoint: {path}')
    reused = load_reused(reuse_report, args.episodes, manifest)
    resource.setrlimit(resource.RLIMIT_NOFILE, (65535, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    lock_path = ROOT / '.runtime/multitask-dp-all-checkpoints.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [dict(epoch=epoch, task=task, status='pending', completed_episodes=0,
                        successes=0, success_rate_percent=None,
                        checkpoint_sha256=manifest[
                            f'20261020_MultitaskDP/checkpoints/epoch{epoch:04d}.ckpt']['sha256'])
                   for epoch in EPOCHS[:-1] for task in TASKS]
        report = dict(status='running', started_at=timestamp(), pid=os.getpid(),
                      target_rollouts=len(EPOCHS) * len(TASKS) * args.episodes,
                      episodes_per_task=args.episodes, start_seed=args.start_seed,
                      max_seed=args.max_seed, min_free_disk_gib=args.min_free_disk_gib,
                      reused_report=str(reuse_report.relative_to(ROOT)),
                      checkpoint_directory=str(bundle.relative_to(ROOT)),
                      weights='ema', condition='full', inference_steps=100,
                      source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      source_sha256={p: checksum(ROOT / p) for p in (
                          'scripts/eval_policy.py', 'scripts/server_eval.sh',
                          'policy/multitask_dp/deploy_policy.py', 'policy/multitask_dp/model.py',
                          'policy/multitask_dp/unet.py', 'envs/_base_task.py',
                          'envs/sensors/tactile.py')},
                      results=[*pending, *reused])
        (output / 'scheduler.pid').write_text(str(os.getpid()) + '\n')
        workers = {}
        last_launch = 0
        cpu_pool = sorted(os.sched_getaffinity(0))

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            while pending or workers:
                for gpu, worker in list(workers.items()):
                    record, process = worker['record'], worker['process']
                    refresh_progress(record, worker['root'], worker['previous'], worker['log'])
                    elapsed = time.monotonic() - worker['started']
                    record['elapsed_seconds'] = round(elapsed, 1)
                    reason = None
                    if elapsed > 18 * 3600:
                        reason = 'task_timeout'
                    elif time.time() - worker['log'].stat().st_mtime > 900:
                        reason = 'progress_timeout'
                    elif record.get('final_result_logged') and process.poll() is None:
                        worker.setdefault('final_at', time.monotonic())
                        if time.monotonic() - worker['final_at'] > 60:
                            reason = 'shutdown_timeout_after_results'
                    if reason:
                        terminate(process)
                    if process.poll() is not None:
                        refresh_progress(record, worker['root'], worker['previous'], worker['log'])
                        record.update(exit_code=process.returncode, finished_at=timestamp())
                        complete = (record['completed_episodes'] == args.episodes and
                                    record.get('final_result_logged'))
                        record['status'] = 'completed' if complete else reason or 'evaluation_incomplete'
                        if reason:
                            record['termination_reason'] = reason
                        worker['stream'].close()
                        print(timestamp(), 'FINISH', record['epoch'], record['task'], record['status'],
                              record['successes'], '/', record['completed_episodes'], flush=True)
                        del workers[gpu]
                stat = os.statvfs(ROOT)
                free_bytes = stat.f_bavail * stat.f_frsize
                if free_bytes < args.min_free_disk_gib * 1024**3:
                    raise RuntimeError(f'Less than {args.min_free_disk_gib} GiB free')
                if pending and time.monotonic() - last_launch >= args.launch_spacing:
                    free = [gpu for gpu in available_gpus() if gpu not in workers]
                    active_tasks = {w['record']['task'] for w in workers.values()}
                    next_record = next((r for r in pending if r['task'] not in active_tasks), None)
                    if free and next_record and memory_headroom() >= args.min_memory_headroom_gib * 1024**3:
                        gpu = free[0]
                        pending.remove(next_record)
                        record = next_record
                        epoch, task = record['epoch'], record['task']
                        run_dir = output / f'epoch{epoch:04d}'
                        run_dir.mkdir(exist_ok=True)
                        logfile = run_dir / f'{task}-simulator.log'
                        result_root = ROOT / 'eval_result/multitask_dp' / task / 'deploy'
                        previous = set(result_root.glob('*/log.log'))
                        environment = os.environ.copy()
                        environment.update(UNIVTAC_DP_BUNDLE=str(bundle), UNIVTAC_DP_EPOCH=str(epoch),
                                           UNIVTAC_DP_WEIGHTS='ema', UNIVTAC_DP_CONDITION='full',
                                           UNIVTAC_NUM_THREADS='1', UNIVTAC_SIM_THREADS='8',
                                           UNIVTAC_MIN_DISK_GIB=str(args.min_free_disk_gib),
                                           PYTHONUNBUFFERED='1',
                                           PYTHONPATH=str(ROOT / '.runtime/multitask-dp-deps') + ':' + str(ROOT))
                        for key in ('CUDA_VISIBLE_DEVICES', 'TRAIN_CONFIG', 'EP_NUM',
                                    'UNIVTAC_DP_CHECKPOINT', 'UNIVTAC_DP_DEVICE'):
                            environment.pop(key, None)
                        command = ['bash', 'scripts/server_eval.sh', str(gpu), task, 'demo',
                                   'multitask_dp/deploy', '--total_num', str(args.episodes),
                                   '--start_seed', str(args.start_seed), '--max_seed', str(args.max_seed)]
                        assigned = {core for w in workers.values() for core in w['cores']}
                        cores = [core for core in cpu_pool if core not in assigned][:8] or cpu_pool[:8]
                        command = ['taskset', '-c', ','.join(map(str, cores)), *command]
                        stream = logfile.open('w')
                        process = subprocess.Popen(command, env=environment, stdout=stream,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        record.update(status='running', physical_gpu=gpu, simulator_pid=process.pid,
                                      started_at=timestamp(), simulator_log=str(logfile.relative_to(ROOT)),
                                      command=command)
                        workers[gpu] = dict(record=record, process=process, stream=stream,
                                            log=logfile, root=result_root, previous=previous,
                                            started=time.monotonic(), cores=cores)
                        last_launch = time.monotonic()
                        print(timestamp(), 'START', epoch, task, 'GPU', gpu, flush=True)
                save(output, report)
                if pending or workers:
                    time.sleep(15)
            report['status'] = ('completed' if all(r['status'] == 'completed' for r in report['results'])
                                else 'completed_with_errors')
        except BaseException as error:
            report.update(status='interrupted', error=repr(error))
            for worker in workers.values():
                terminate(worker['process'])
                refresh_progress(worker['record'], worker['root'], worker['previous'], worker['log'])
                worker['record']['status'] = 'interrupted'
                worker['stream'].close()
            raise
        finally:
            report['finished_at'] = timestamp()
            save(output, report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
