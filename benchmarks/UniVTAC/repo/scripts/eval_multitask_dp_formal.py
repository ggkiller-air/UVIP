"""Queue 720 new seed-paired full-input EMA rollouts and publish a live report."""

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
from eval_hypernet_suite import ROOT, checksum, refresh_progress, terminate, timestamp
from eval_multitask_dp_available_gpus import TASKS
from report_multitask_dp_formal import EPOCHS, common_episodes, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--launch-spacing', type=int, default=90)
    parser.add_argument('--min-memory-headroom-gib', type=float, default=12)
    parser.add_argument('--min-free-disk-gib', type=int, default=30)
    args = parser.parse_args()
    os.chdir(ROOT)
    bundle, output = args.bundle.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        parser.error('Refusing to overwrite an existing formal evaluation')
    verification = json.loads((bundle / 'download-verification.json').read_text())
    manifest = verification['files']
    checksums = {}
    for epoch in EPOCHS:
        relative = f'20261020_MultitaskDP/checkpoints/epoch{epoch:04d}.ckpt'
        checkpoint = bundle / 'checkpoints' / f'epoch{epoch:04d}.ckpt'
        if relative not in manifest or checkpoint.stat().st_size != manifest[relative]['size']:
            raise ValueError(f'Missing or incomplete checkpoint: {checkpoint}')
        checksums[epoch] = manifest[relative]['sha256']
    resource.setrlimit(resource.RLIMIT_NOFILE, (65535, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    lock_path = ROOT / '.runtime/multitask-dp-formal.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = [dict(epoch=epoch, task=task, checkpoint_sha256=checksums[epoch], runs=[])
                   for epoch in EPOCHS for task in TASKS]
        by_key = {(r['epoch'], r['task']): r for r in records}
        pending = [dict(epoch=epoch, task=task, start_seed=2000000, count=30, round=0)
                   for epoch in EPOCHS for task in TASKS]
        next_seed = {task: 2000030 for task in TASKS}
        stalled_rounds = {task: 0 for task in TASKS}
        previous_common = {task: 0 for task in TASKS}
        report = dict(status='running', started_at=timestamp(), pid=os.getpid(),
                      target_rollouts=720, episodes_per_task=30, initial_environment_seed=2000000,
                      diffusion_seed_base=1000000, max_error_retries_per_seed=1,
                      checkpoint_directory=str(bundle.relative_to(ROOT)),
                      weights='ema', condition='full', inference_steps=100,
                      task_config='demo', deploy_config='multitask_dp/deploy',
                      source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      source_sha256={p: checksum(ROOT / p) for p in (
                          'scripts/eval_policy.py', 'scripts/server_eval.sh',
                          'scripts/eval_multitask_dp_formal.py', 'scripts/report_multitask_dp_formal.py',
                          'policy/multitask_dp/deploy_policy.py', 'policy/multitask_dp/model.py',
                          'policy/multitask_dp/unet.py', 'envs/_base_task.py',
                          'envs/sensors/tactile.py')}, results=records)
        (output / 'scheduler.pid').write_text(str(os.getpid()) + '\n')
        workers = {}
        last_launch = 0.0
        cpu_pool = sorted(os.sched_getaffinity(0))
        round_number = 0

        def interrupt(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            while True:
                for gpu, worker in list(workers.items()):
                    run, process = worker['run'], worker['process']
                    refresh_progress(run, worker['root'], worker['previous'], worker['log'])
                    elapsed = time.monotonic() - worker['started']
                    run['elapsed_seconds'] = round(elapsed, 1)
                    reason = None
                    if elapsed > 18 * 3600:
                        reason = 'task_timeout'
                    elif time.time() - worker['log'].stat().st_mtime > 900:
                        reason = 'progress_timeout'
                    elif run.get('final_result_logged') and process.poll() is None:
                        worker.setdefault('final_at', time.monotonic())
                        if time.monotonic() - worker['final_at'] > 60:
                            reason = 'shutdown_timeout_after_results'
                    if reason:
                        terminate(process)
                    if process.poll() is not None:
                        refresh_progress(run, worker['root'], worker['previous'], worker['log'])
                        run.update(exit_code=process.returncode, finished_at=timestamp(),
                                   status='finished' if process.returncode == 0 else reason or 'error')
                        worker['stream'].close()
                        print(timestamp(), 'FINISH', run['epoch'], run['task'],
                              run['status'], run['completed_episodes'], flush=True)
                        del workers[gpu]
                stat = os.statvfs(ROOT)
                free_bytes = stat.f_bavail * stat.f_frsize
                if free_bytes < args.min_free_disk_gib * 1024**3:
                    raise RuntimeError(f'Less than {args.min_free_disk_gib} GiB free')

                if not pending and not workers:
                    paired, _ = common_episodes(report)
                    missing = {task: 30 - len(paired[task]) for task in TASKS}
                    if not any(missing.values()):
                        report['status'] = 'completed'
                        break
                    round_number += 1
                    if round_number > 20 or any(
                            stalled_rounds[task] >= 3 for task in TASKS if missing[task]):
                        report['status'] = 'incomplete_after_retries'
                        report['missing_paired_episodes'] = missing
                        break
                    for task in TASKS:
                        if not missing[task]:
                            continue
                        if len(paired[task]) <= previous_common[task]:
                            stalled_rounds[task] += 1
                        else:
                            stalled_rounds[task] = 0
                        previous_common[task] = len(paired[task])
                        start, count = next_seed[task], missing[task]
                        next_seed[task] += count
                        for epoch in EPOCHS:
                            pending.append(dict(epoch=epoch, task=task, start_seed=start,
                                                count=count, round=round_number))
                    print(timestamp(), 'SUPPLEMENT', missing, flush=True)

                if pending and time.monotonic() - last_launch >= args.launch_spacing:
                    free = [gpu for gpu in available_gpus() if gpu not in workers]
                    active_tasks = {w['run']['task'] for w in workers.values()}
                    job = next((j for j in pending if j['task'] not in active_tasks), None)
                    if free and job and memory_headroom() >= args.min_memory_headroom_gib * 1024**3:
                        gpu = free[0]
                        pending.remove(job)
                        epoch, task = job['epoch'], job['task']
                        run_dir = output / f'epoch{epoch:04d}'
                        run_dir.mkdir(exist_ok=True)
                        logfile = run_dir / f"{task}-round{job['round']}-simulator.log"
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
                                   'multitask_dp/deploy', '--total_num', str(job['count']),
                                   '--start_seed', str(job['start_seed']),
                                   '--max_seed', str(job['start_seed'] + job['count'] - 1),
                                   '--diffusion_seed_base', '1000000', '--retry_errors', '1']
                        assigned = {core for w in workers.values() for core in w['cores']}
                        cores = [core for core in cpu_pool if core not in assigned][:8] or cpu_pool[:8]
                        command = ['taskset', '-c', ','.join(map(str, cores)), *command]
                        stream = logfile.open('w')
                        process = subprocess.Popen(command, env=environment, stdout=stream,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        run = dict(**job, status='running', completed_episodes=0, successes=0,
                                   physical_gpu=gpu, simulator_pid=process.pid, started_at=timestamp(),
                                   simulator_log=str(logfile.relative_to(ROOT)), command=command)
                        by_key[epoch, task]['runs'].append(run)
                        workers[gpu] = dict(run=run, process=process, stream=stream, log=logfile,
                                            root=result_root, previous=previous,
                                            started=time.monotonic(), cores=cores)
                        last_launch = time.monotonic()
                        print(timestamp(), 'START', epoch, task, 'GPU', gpu,
                              'SEEDS', job['start_seed'], job['start_seed'] + job['count'] - 1,
                              flush=True)
                report['queued_jobs'] = len(pending)
                report['running_jobs'] = len(workers)
                save_report(output, report)
                if pending or workers:
                    time.sleep(15)
            report['finished_at'] = timestamp()
        except BaseException as error:
            report.update(status='interrupted', error=repr(error), finished_at=timestamp())
            for worker in workers.values():
                terminate(worker['process'])
                refresh_progress(worker['run'], worker['root'], worker['previous'], worker['log'])
                worker['run']['status'] = 'interrupted'
                worker['stream'].close()
            raise
        finally:
            save_report(output, report)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
