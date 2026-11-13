"""Evaluate verified Stage 2 snapshots on idle GPUs with live, separate scores."""

import argparse
import copy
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

SNAPSHOTS = ('epoch0010', 'epoch0020', 'latest')


class AdoptedProcess:
    """Monitor an existing simulator after restarting only its scheduler."""

    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
            stat = Path(f'/proc/{self.pid}/stat').read_text()
            return 0 if stat.rsplit(')', 1)[1].split()[0] == 'Z' else None
        except (ProcessLookupError, FileNotFoundError):
            return 0

    @property
    def returncode(self):
        return self.poll()

    def wait(self, timeout=None):
        started = time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic() - started >= timeout:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(0.2)
        return self.returncode


def completed_seeds(record):
    episodes = {}
    for directory in record.get('result_directories', []):
        path = ROOT / directory / 'metadata.json'
        if path.exists():
            for seed, episode in json.loads(path.read_text()).items():
                if episode.get('result') in ('success', 'failed'):
                    episodes[int(seed)] = episode['result']
    return episodes


def refresh_worker(worker):
    record, attempt = worker['record'], worker['attempt']
    refresh_progress(attempt, worker['root'], worker['previous'], worker['log'])
    for key in ('current_seed', 'latest_simulation_step', 'latest_policy_action'):
        if key in attempt:
            record[key] = attempt[key]
    for key in ('result_directories', 'videos', 'excluded_error_seeds'):
        record[key] = worker['base'].get(key, []) + attempt.get(key, [])
    record['completed_episodes'] = worker['base']['completed_episodes'] + attempt.get('completed_episodes', 0)
    record['successes'] = worker['base']['successes'] + attempt.get('successes', 0)
    record['final_result_logged'] = attempt.get('final_result_logged', False)
    record['success_rate_percent'] = (100 * record['successes'] / 10
                                      if record['completed_episodes'] == 10 else None)


def eligible_gpus(args):
    if not args.allow_shared_gpu:
        return available_gpus(args.gpus)
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    return [int(index) for index, free, utilization in
            (line.split(',') for line in output.splitlines())
            if int(index) in args.gpus and int(free) >= 12000 and int(utilization) <= 10]


def save(output, report):
    write_report(output / 'summary.json', report)
    records = {(r['snapshot'], r['task']): r for r in report['results']}
    snapshots = list(dict.fromkeys(r['snapshot'] for r in report['results']))
    teachers = report.get('teacher_history', {}).get('checkpoints', {})
    labels = report.get('snapshot_labels', {})
    lines = ['# Stage 2 Transformer evaluation', '',
             f"- Status: **{report['status']}**; updated: {report['updated_at']}",
             f"- Completed: {report['total_completed_episodes']}/{report['target_rollouts']} episodes.",
             f'- {len(snapshots)} student snapshots, eight tasks, ten valid episodes per cell; EMA, full sensors, FP32, 100 DDPM steps.',
             '- One seed group; environment seeds start at 1000000, diffusion seed = 1000000 + environment seed.',
             '- Reset/runtime errors are excluded. Incomplete cells have no final success rate.',
             '- Cells show successes/episodes (success rate); avg is the equal-weight mean across eight tasks, published only when all eight cells are complete.']
    if teachers:
        history = report['teacher_history']
        lines += ['- Teacher columns are historical EMA/full-input/100-DDPM results: 30 episodes per task, environment seeds starting at 2000000. '
                  'Student seeds start at 1000000; teacher/student results are not seed-paired and are not pooled.',
                  f"- Teacher source: `{history['source']}`; original rollout artifacts were deleted during the authorized 2026-10-26 cleanup."]
    headers = list(teachers) + [labels.get(s, s) for s in snapshots]
    lines += ['', '| Task | ' + ' | '.join(headers) + ' |',
              '| --- | ' + ' | '.join('---' for _ in headers) + ' |']
    for task in TASKS:
        cells = [f"{teacher['successes_by_task'][task]}/{teacher['episodes_per_task']} "
                 f"({100 * teacher['successes_by_task'][task] / teacher['episodes_per_task']:.1f}%)"
                 for teacher in teachers.values()]
        for snapshot in snapshots:
            record = records[snapshot, task]
            score = f"{record['successes']}/{record['completed_episodes']}"
            cells.append(f"{score} ({record['success_rate_percent']:.1f}%)" if record['status'] == 'completed'
                         else f"{record['status']} ({score})")
        lines.append('| ' + task + ' | ' + ' | '.join(cells) + ' |')
    averages = [f"{100 * sum(t['successes_by_task'].values()) / (len(TASKS) * t['episodes_per_task']):.2f}%"
                for t in teachers.values()]
    for snapshot in snapshots:
        rows = [records[snapshot, task] for task in TASKS]
        averages.append(f"{sum(r['success_rate_percent'] for r in rows) / len(TASKS):.2f}%"
                        if all(r['status'] == 'completed' for r in rows) else '— (incomplete)')
    lines.append('| **avg** | ' + ' | '.join(averages) + ' |')
    lines += ['', 'Checkpoint hashes, commands, excluded seeds, logs and videos: `summary.json`.', '']
    temporary = output / 'results.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(output / 'results.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-free-disk-gib', type=int, default=30)
    parser.add_argument('--max-workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--snapshots', nargs='+', default=list(SNAPSHOTS),
                        help='Checkpoint stems to evaluate; --resume appends missing snapshot/task cells')
    parser.add_argument('--teacher-history', type=Path,
                        help='Historical teacher counts and source, displayed separately from student rollouts')
    parser.add_argument('--adopt-workers', action='store_true',
                        help='Keep live simulator process groups from a stopped scheduler')
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--allow-shared-gpu', action='store_true',
                        help='Allow specified GPUs with existing allocations, 12 GiB free and low utilization')
    args = parser.parse_args()
    if len(set(args.snapshots)) != len(args.snapshots) or any(Path(s).name != s for s in args.snapshots):
        parser.error('Snapshot names must be unique checkpoint stems without directory components')
    if args.max_workers < 1 or args.min_free_disk_gib < 1:
        parser.error('Worker and disk limits must be positive')
    os.chdir(ROOT)
    bundle, output = args.bundle.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.allow_shared_gpu and not args.gpus:
        parser.error('Shared GPU use requires explicit physical GPU indices')
    if args.adopt_workers and not args.resume:
        parser.error('Adopting simulators requires --resume')
    if (output / 'summary.json').exists() and not args.resume:
        parser.error('Refusing to overwrite an evaluation')
    verification = json.loads((bundle / 'download-verification.json').read_text())
    old_report = json.loads((output / 'summary.json').read_text()) if args.resume else None
    snapshots = list(dict.fromkeys([r['snapshot'] for r in old_report['results']] + args.snapshots)) if old_report else args.snapshots
    for snapshot in snapshots:
        filename = snapshot + '.ckpt'
        path = bundle / 'checkpoints' / filename
        expected = verification['files'][filename]
        previous = [r for r in old_report['results'] if r['snapshot'] == snapshot] if old_report else []
        if (snapshot not in args.snapshots and len(previous) == len(TASKS)
                and all(len(completed_seeds(r)) == 10 for r in previous)):
            if any(r['checkpoint_sha256'] != expected['sha256'] for r in previous):
                raise ValueError(f'Archived checkpoint identity differs: {snapshot}')
            # Finished snapshots retain their manifest identity and rollout evidence;
            # their large checkpoint files need not remain on disk to append new runs.
            continue
        if path.stat().st_size != expected['size'] or checksum(path) != expected['sha256']:
            raise ValueError(f'Checkpoint verification failed: {path}')
        preflight = json.loads((output / f'{snapshot}-preflight.json').read_text())
        if preflight['status'] != 'passed' or preflight['checkpoint_sha256'] != expected['sha256']:
            raise ValueError(f'Missing matching real-model preflight: {snapshot}')
    resource.setrlimit(resource.RLIMIT_NOFILE, (65535, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    with (ROOT / '.runtime/stage2-transformer-eval.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [dict(snapshot=snapshot, task=task, status='pending', successes=0,
                        completed_episodes=0, success_rate_percent=None,
                        checkpoint_sha256=verification['files'][snapshot + '.ckpt']['sha256'])
                   for snapshot in snapshots for task in TASKS]
        report = dict(status='waiting_for_idle_gpu', started_at=timestamp(), pid=os.getpid(),
                      target_rollouts=len(snapshots) * len(TASKS) * 10, episodes_per_task=10, seed_groups=1,
                      start_seed=1000000, max_seed=1000099, diffusion_seed_base=1000000,
                      weights='ema', condition='full', inference_steps=100, task_config='demo',
                      max_workers=args.max_workers, checkpoint_directory=str(bundle.relative_to(ROOT)),
                      source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      source_sha256={p: checksum(ROOT / p) for p in (
                          'scripts/eval_policy.py', 'scripts/server_eval.sh',
                          'scripts/eval_stage2_transformer.py', 'policy/multitask_dp/deploy_policy.py',
                          'policy/multitask_dp/stage2.py', 'policy/multitask_dp/model.py',
                          'policy/multitask_dp/unet.py', 'envs/_base_task.py', 'envs/sensors/tactile.py')},
                      results=list(pending))
        adopted = []
        if args.resume:
            old = json.loads((output / 'summary.json').read_text())
            if old['checkpoint_directory'] != report['checkpoint_directory']:
                raise ValueError('Resume checkpoint bundle differs')
            archive = output / f"summary-before-resume-{time.time_ns()}.json"
            archive.write_text(json.dumps(old, indent=2) + '\n')
            report.update(started_at=old['started_at'], resumed_at=timestamp(),
                          resumed_from=str(archive.relative_to(ROOT)), results=old['results'])
            existing = {(r['snapshot'], r['task']) for r in report['results']}
            report['results'].extend(r for r in pending if (r['snapshot'], r['task']) not in existing)
            report['source_history'] = old.get('source_history', []) + [
                {key: old[key] for key in ('source_commit', 'source_sha256') if key in old}]
            for key in ('teacher_history', 'snapshot_labels', 'extension_history'):
                if key in old:
                    report[key] = old[key]
            pending = []
            for record in report['results']:
                if record['checkpoint_sha256'] != verification['files'][record['snapshot'] + '.ckpt']['sha256']:
                    raise ValueError('Resume checkpoint identity differs')
                live = (args.adopt_workers and record['status'] == 'running'
                        and AdoptedProcess(record['simulator_pid']).poll() is None)
                if live:
                    command_line = Path(f"/proc/{record['simulator_pid']}/cmdline").read_bytes().split(b'\0')
                    if b'scripts/eval_policy.py' not in command_line or record['task'].encode() not in command_line:
                        raise ValueError('Live simulator command differs from the saved worker')
                    adopted.append(record)
                    continue
                episodes = completed_seeds(record)
                if len(episodes) > 10:
                    raise ValueError('Resume contains more than ten completed seeds')
                record['completed_episodes'] = len(episodes)
                record['successes'] = sum(value == 'success' for value in episodes.values())
                record['status'] = 'completed' if len(episodes) == 10 else 'pending'
                record['success_rate_percent'] = 10 * record['successes'] if len(episodes) == 10 else None
                if len(episodes) < 10:
                    pending.append(record)
        report.setdefault('snapshot_labels', {}).update({'latest': 'latest (E43)',
            'epoch0192_step416000': 'epoch0192 (step416000)'})
        if args.teacher_history:
            report['teacher_history'] = json.loads(args.teacher_history.read_text())
        report.update(allowed_gpus=args.gpus, allow_shared_gpu=args.allow_shared_gpu,
                      min_free_disk_gib=args.min_free_disk_gib)
        (output / 'scheduler.pid').write_text(str(os.getpid()) + '\n')
        workers, last_launch = {}, 0
        cpu_pool = sorted(os.sched_getaffinity(0))
        for record in adopted:
            result_root = ROOT / 'eval_result/multitask_dp' / record['task'] / 'deploy'
            directories = record.get('result_directories', [])
            started_at = time.strptime(record['started_at'][:19], '%Y-%m-%dT%H:%M:%S')
            start_name = time.strftime('%Y-%m-%d_%H:%M:%S', started_at)
            current = [d for d in directories if Path(d).name >= start_name]
            base = copy.deepcopy(record)
            base['result_directories'] = [d for d in directories if d not in current]
            base['videos'] = [v for v in record.get('videos', [])
                              if not any(v.startswith(d + '/') for d in current)]
            seeds = completed_seeds(base)
            base['completed_episodes'] = len(seeds)
            base['successes'] = sum(value == 'success' for value in seeds.values())
            base['excluded_error_seeds'] = []
            logfile = ROOT / record['simulator_log']
            cores = [int(c) for c in record['command'][2].split(',')]
            workers[record['physical_gpu']] = dict(
                record=record, process=AdoptedProcess(record['simulator_pid']),
                stream=logfile.open('a'), log=logfile, root=result_root,
                previous=set(result_root.glob('*/log.log')) - {ROOT / d / 'log.log' for d in current},
                cores=cores, started=time.monotonic(), base=base, attempt={})
            print(timestamp(), 'ADOPT', record['snapshot'], record['task'],
                  'GPU', record['physical_gpu'], 'PID', record['simulator_pid'], flush=True)

        def interrupt(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            while pending or workers:
                for gpu, worker in list(workers.items()):
                    record, process = worker['record'], worker['process']
                    refresh_worker(worker)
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
                        refresh_worker(worker)
                        complete = record['completed_episodes'] == 10 and record.get('final_result_logged')
                        record.update(status='completed' if complete else reason or 'evaluation_incomplete',
                                      exit_code=process.returncode, finished_at=timestamp())
                        if not complete:
                            record['success_rate_percent'] = None
                        worker['stream'].close()
                        print(timestamp(), 'FINISH', record['snapshot'], record['task'],
                              record['status'], record['successes'], '/', record['completed_episodes'], flush=True)
                        del workers[gpu]
                        if not complete and len(record.get('attempts', [])) < 4:
                            episodes = completed_seeds(record)
                            if len(episodes) < 10:
                                if reason == 'progress_timeout' and record.get('current_seed') not in episodes:
                                    seed = record.get('current_seed')
                                    if seed is not None:
                                        record.setdefault('excluded_timeout_seeds', []).append(dict(
                                            seed=seed, reason='No simulation progress for 900 seconds',
                                            simulator_log=record['simulator_log']))
                                record.update(status='pending', completed_episodes=len(episodes),
                                              successes=sum(v == 'success' for v in episodes.values()))
                                record.setdefault('recovery_reasons', []).append(reason or 'evaluation_incomplete')
                                pending.append(record)
                                print(timestamp(), 'REQUEUE', record['snapshot'], record['task'], flush=True)
                stat = os.statvfs(ROOT)
                free_disk = stat.f_bavail * stat.f_frsize
                disk_ready = free_disk >= args.min_free_disk_gib * 1024**3
                report['free_disk_gib'] = round(free_disk / 1024**3, 2)
                # Low space delays new work; completed episodes and the queue survive.
                if disk_ready and pending and len(workers) < args.max_workers and time.monotonic() - last_launch >= 90:
                    free = [gpu for gpu in eligible_gpus(args) if gpu not in workers]
                    active_tasks = {worker['record']['task'] for worker in workers.values()}
                    record = next((r for r in pending if r['task'] not in active_tasks), None)
                    if free and record and memory_headroom() >= 16 * 1024**3:
                        gpu = free[0]
                        pending.remove(record)
                        snapshot, task = record['snapshot'], record['task']
                        directory = output / snapshot
                        directory.mkdir(exist_ok=True)
                        logfile = directory / f'{task}-simulator-{time.time_ns()}.log'
                        result_root = ROOT / 'eval_result/multitask_dp' / task / 'deploy'
                        previous = set(result_root.glob('*/log.log'))
                        environment = os.environ.copy()
                        for key in list(environment):
                            if key.startswith('UNIVTAC_DP_') or key in ('CUDA_VISIBLE_DEVICES', 'TRAIN_CONFIG', 'EP_NUM'):
                                environment.pop(key)
                        environment.update(UNIVTAC_DP_BUNDLE=str(bundle),
                                           UNIVTAC_DP_CHECKPOINT=str(bundle / 'checkpoints' / (snapshot + '.ckpt')),
                                           UNIVTAC_DP_WEIGHTS='ema', UNIVTAC_DP_CONDITION='full',
                                           UNIVTAC_NUM_THREADS='1', UNIVTAC_SIM_THREADS='8',
                                           UNIVTAC_MIN_DISK_GIB=str(args.min_free_disk_gib), PYTHONUNBUFFERED='1',
                                           PYTHONPATH=str(ROOT / '.runtime/multitask-dp-deps') + ':' + str(ROOT))
                        assigned = {core for worker in workers.values() for core in worker['cores']}
                        cores = [core for core in cpu_pool if core not in assigned][:8] or cpu_pool[:8]
                        episodes = completed_seeds(record)
                        start_seed = max(episodes, default=999999) + 1
                        excluded = {item['seed'] for item in record.get('excluded_timeout_seeds', [])}
                        while start_seed in excluded:
                            start_seed += 1
                        if start_seed > 1000099:
                            record['status'] = 'evaluation_incomplete'
                            continue
                        remaining = 10 - len(episodes)
                        command = ['taskset', '-c', ','.join(map(str, cores)), 'bash',
                                   'scripts/server_eval.sh', str(gpu), task, 'demo', 'multitask_dp/deploy',
                                   '--total_num', str(remaining), '--start_seed', str(start_seed), '--max_seed', '1000099',
                                   '--diffusion_seed_base', '1000000', '--retry_errors', '1']
                        base = copy.deepcopy(record)
                        record.setdefault('attempts', []).append(dict(command=command,
                            simulator_log=str(logfile.relative_to(ROOT)), started_at=timestamp(),
                            previously_completed=len(episodes)))
                        stream = logfile.open('w')
                        process = subprocess.Popen(command, env=environment, stdout=stream,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        record.update(status='running', physical_gpu=gpu, simulator_pid=process.pid,
                                      simulator_log=str(logfile.relative_to(ROOT)), command=command,
                                      started_at=timestamp())
                        workers[gpu] = dict(record=record, process=process, stream=stream, log=logfile,
                                            root=result_root, previous=previous, cores=cores, started=time.monotonic(),
                                            base=base, attempt={})
                        last_launch = time.monotonic()
                        print(timestamp(), 'START', snapshot, task, 'GPU', gpu, flush=True)
                report['status'] = ('running' if workers else
                                    ('waiting_for_idle_gpu' if disk_ready else 'waiting_for_disk') if pending else 'finishing')
                report.update(queued_jobs=len(pending), running_jobs=len(workers))
                save(output, report)
                if pending or workers:
                    time.sleep(15)
            report['status'] = ('completed' if all(r['status'] == 'completed' for r in report['results'])
                                else 'completed_with_errors')
        except BaseException as error:
            report.update(status='interrupted', error=repr(error))
            for worker in workers.values():
                terminate(worker['process'])
                refresh_worker(worker)
                worker['record'].update(status='interrupted', success_rate_percent=None)
                worker['stream'].close()
            raise
        finally:
            report['finished_at'] = timestamp()
            save(output, report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
