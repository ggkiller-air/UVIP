import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TASKS = (
    'lift_can',
    'lift_bottle',
    'insert_HDMI',
    'pull_out_key',
    'put_bottle_in_shelf',
    'grasp_classify',
)
EXCLUDED_TASKS = ('insert_hole', 'insert_tube')


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_report(path, report):
    report['updated_at'] = timestamp()
    report['total_completed_episodes'] = sum(record['completed_episodes'] for record in report['results'])
    report['total_successes'] = sum(record['successes'] for record in report['results'])
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def terminate(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def refresh_progress(record, result_root, previous, simulator_log):
    result_logs = sorted(set(result_root.glob('*/log.log')) - previous)
    record['result_directories'] = [str(path.parent.relative_to(ROOT)) for path in result_logs]
    log_text = '\n'.join(path.read_text(errors='replace') for path in result_logs)
    totals = re.findall(r'Total (\d+)/(\d+)\(([\d.]+)%\) success\.', log_text)
    if totals:
        successes, completed, rate = totals[-1]
        record.update(successes=int(successes), completed_episodes=int(completed), success_rate_percent=float(rate))
    errors = re.findall(r'Seed (\d+) occurred exception: ([^\n]+)', log_text)
    record['excluded_error_seeds'] = [{'seed': int(seed), 'error': error} for seed, error in errors]
    finals = re.findall(r'Final Result: (\d+)/(\d+)\(([\d.]+)%\) success\.', log_text)
    record['final_result_logged'] = bool(finals)
    record['videos'] = [
        str(video.relative_to(ROOT))
        for path in result_logs
        for video in sorted((path.parent / 'video').glob('*.mp4'))
    ]
    if simulator_log.is_file():
        with simulator_log.open('rb') as stream:
            stream.seek(max(0, simulator_log.stat().st_size - 8192))
            tail = stream.read().decode(errors='replace')
        seeds = re.findall(r'Setting seed: (\d+)', tail)
        if seeds:
            record['current_seed'] = int(seeds[-1])
        steps = re.findall(r'Step\s+(\d+).*?action\s+(\d+)', tail)
        if steps:
            record['latest_simulation_step'] = int(steps[-1][0])
            record['latest_policy_action'] = int(steps[-1][1])


def main():
    parser = argparse.ArgumentParser(description='Serial six-task HyperNet evaluation; insert_hole and insert_tube are excluded.')
    parser.add_argument('--gpu', type=int, default=3)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--start-seed', type=int, default=1000000)
    parser.add_argument('--max-seed', type=int, default=1001999)
    parser.add_argument('--task-timeout-hours', type=float, default=18)
    parser.add_argument('--startup-timeout-seconds', type=int, default=600)
    parser.add_argument('--debug-record', action='store_true')
    parser.add_argument('--debug-snapshot-every', type=int, default=25)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0 or args.episodes < 1 or args.task_timeout_hours <= 0:
        parser.error('GPU must be nonnegative; episode count and timeout must be positive.')
    if args.max_seed - args.start_seed + 1 < args.episodes:
        parser.error('The seed range must accommodate the requested episode count.')
    if args.debug_snapshot_every < 1:
        parser.error('Debug snapshot interval must be positive.')
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'summary.json'
    if report_path.exists():
        parser.error(f'Refusing to overwrite an existing evaluation: {report_path}')
    lock_path = ROOT / '.runtime' / f'hypernet-eval-gpu-{args.gpu}.lock'
    with lock_path.open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another HyperNet suite already holds GPU {args.gpu}.')
        report = {
            'status': 'running',
            'pid': os.getpid(),
            'started_at': timestamp(),
            'physical_gpu': args.gpu,
            'episodes_per_task': args.episodes,
            'start_seed': args.start_seed,
            'max_seed': args.max_seed,
            'tasks': args.tasks,
            'excluded_tasks': list(EXCLUDED_TASKS),
            'exclusion_reason': 'User requested permanent exclusion after initialization planning failures on six seeds per task.',
            'task_config': 'demo',
            'deploy_config': 'ACT/deploy',
            'expert_check': False,
            'error_episodes_counted': False,
            'debug_record': args.debug_record,
            'debug_snapshot_every': args.debug_snapshot_every,
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'source_diff': subprocess.check_output(['git', 'diff', '--', 'scripts/eval_policy.py', 'policy/ACT', 'envs/_base_task.py', 'envs/sensors/tactile.py'], text=True),
            'evaluation_entry_sha256': checksum(ROOT / 'scripts/eval_policy.py'),
            'debug_recorder_sha256': checksum(ROOT / 'scripts/act_eval_debug.py') if args.debug_record else None,
            'results': [],
        }
        write_report(report_path, report)
        (output / 'runner.pid').write_text(str(os.getpid()) + '\n')
        for task in args.tasks:
            checkpoint = ROOT / 'checkpoints/1013ACTHyperNet' / task
            record = {
                'task': task,
                'status': 'preflight',
                'checkpoint': str(checkpoint.relative_to(ROOT)),
                'completed_episodes': 0,
                'successes': 0,
                'success_rate_percent': None,
            }
            report['results'].append(record)
            report['current_task'] = task
            write_report(report_path, report)
            print(f'[{timestamp()}] PREFLIGHT {task}', flush=True)
            record['artifact_sha256'] = {
                name: checksum(checkpoint / name)
                for name in ('policy_last.ckpt', 'dataset_stats.pkl', 'resolved_config.yml')
            }
            smoke_log = output / f'{task}-smoke.log'
            smoke_report = output / f'{task}-smoke.json'
            with smoke_log.open('w') as stream:
                smoke = subprocess.run([
                    sys.executable, 'scripts/smoke_release_policy.py', '--device', 'cpu',
                    '--task', task, '--run-dir', str(checkpoint), '--output', str(smoke_report),
                ], stdout=stream, stderr=subprocess.STDOUT, timeout=180)
            record['preflight_exit_code'] = smoke.returncode
            record['preflight_report'] = str(smoke_report.relative_to(ROOT))
            if smoke.returncode != 0:
                record['status'] = 'preflight_failed'
                write_report(report_path, report)
                continue
            simulator_log = output / f'{task}-simulator.log'
            result_root = ROOT / 'eval_result/ACT' / task / 'deploy'
            previous = set(result_root.glob('*/log.log'))
            environment = os.environ.copy()
            environment['ACT_RUN_DIR'] = str(checkpoint)
            environment['PYTHONUNBUFFERED'] = '1'
            environment.pop('TRAIN_CONFIG', None)
            environment.pop('EP_NUM', None)
            command = [
                'bash', 'scripts/server_eval.sh', str(args.gpu), task, 'demo', 'ACT/deploy',
                '--total_num', str(args.episodes), '--start_seed', str(args.start_seed),
                '--max_seed', str(args.max_seed),
            ]
            if args.debug_record:
                command.extend(['--debug_record', '--debug_snapshot_every', str(args.debug_snapshot_every)])
            record.update(status='running', started_at=timestamp(), simulator_log=str(simulator_log.relative_to(ROOT)), command=command)
            write_report(report_path, report)
            print(f'[{timestamp()}] START {task}: {args.episodes} valid episodes', flush=True)
            begin = time.monotonic()
            abort_reason = None
            last_count = -1
            with simulator_log.open('w') as stream:
                process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                record['simulator_pid'] = process.pid
                write_report(report_path, report)
                try:
                    while process.poll() is None:
                        refresh_progress(record, result_root, previous, simulator_log)
                        record['elapsed_seconds'] = round(time.monotonic() - begin, 2)
                        write_report(report_path, report)
                        if record['completed_episodes'] != last_count:
                            last_count = record['completed_episodes']
                            print(f'[{timestamp()}] PROGRESS {task}: {record["successes"]}/{last_count} successes; target={args.episodes}', flush=True)
                        disk = os.statvfs(ROOT)
                        if disk.f_bavail * disk.f_frsize < 100 * 1024**3:
                            abort_reason = 'low_disk_space'
                        elif time.monotonic() - begin > args.task_timeout_hours * 3600:
                            abort_reason = 'task_timeout'
                        elif not record['result_directories'] and time.monotonic() - begin > args.startup_timeout_seconds:
                            abort_reason = 'startup_timeout'
                        elif simulator_log.exists() and time.time() - simulator_log.stat().st_mtime > args.startup_timeout_seconds:
                            abort_reason = 'progress_timeout'
                        if abort_reason:
                            terminate(process)
                            break
                        time.sleep(30)
                except BaseException:
                    terminate(process)
                    raise
            refresh_progress(record, result_root, previous, simulator_log)
            record.update(exit_code=process.wait(), elapsed_seconds=round(time.monotonic() - begin, 2), finished_at=timestamp())
            if abort_reason:
                record['status'] = abort_reason
            elif record['exit_code'] == 0 and record['completed_episodes'] == args.episodes and record['final_result_logged']:
                record['status'] = 'completed'
            else:
                record['status'] = 'evaluation_incomplete'
            write_report(report_path, report)
            print(f'[{timestamp()}] FINISH {task}: {record["status"]}; successes={record["successes"]}/{record["completed_episodes"]}', flush=True)
            if abort_reason == 'low_disk_space':
                break
        report['total_completed_episodes'] = sum(record['completed_episodes'] for record in report['results'])
        report['total_successes'] = sum(record['successes'] for record in report['results'])
        report['status'] = 'completed' if len(report['results']) == len(args.tasks) and all(record['status'] == 'completed' for record in report['results']) else 'completed_with_errors'
        report['finished_at'] = timestamp()
        report.pop('current_task', None)
        write_report(report_path, report)
        print(f'[{timestamp()}] SUITE {report["status"]}: {report["total_successes"]}/{report["total_completed_episodes"]}; report={report_path}', flush=True)
        return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
