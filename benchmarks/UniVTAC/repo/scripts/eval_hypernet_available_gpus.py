import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from eval_hypernet_suite import EXCLUDED_TASKS, ROOT, TASKS, timestamp, write_report


def available_gpus(allowed=None):
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits',
    ], text=True)
    occupied = {line.split(',')[0].strip() for line in processes.splitlines() if ',' in line}
    available = []
    for line in output.splitlines():
        index, uuid, free_memory, utilization = (value.strip() for value in line.split(','))
        index, free_memory, utilization = int(index), int(free_memory), int(utilization)
        if allowed is not None and index not in allowed:
            continue
        if uuid not in occupied and free_memory >= 20000 and utilization <= 10:
            available.append(index)
    return available


def memory_headroom():
    maximum = Path('/sys/fs/cgroup/memory.max')
    current = Path('/sys/fs/cgroup/memory.current')
    if maximum.is_file() and current.is_file() and maximum.read_text().strip() != 'max':
        return int(maximum.read_text()) - int(current.read_text())
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


def save_results(output, report):
    write_report(output / 'summary.json', report)
    lines = [
        '# ACT HyperNet 评估结果', '',
        f'- 状态：`{report["status"]}`；更新：{report["updated_at"]}',
        f'- Checkpoints：`checkpoints/1013ACTHyperNet/`；本轮目标：每任务 {report["episodes_per_task"]} 个有效 episode。',
        f'- 总进度：{report["total_completed_episodes"]}/{len(report["results"]) * report["episodes_per_task"]}；已完成样本成功：{report["total_successes"]}/{report["total_completed_episodes"]}。',
        f'- 启动：{report.get("started_at", "—")}；结束：{report.get("finished_at", "尚未结束")}。',
        f'- 起始 seed：{report.get("start_seed", "见各任务 summary.json")}；每个有效 episode 使用不同 seed；旧的 10 次筛选结果不合并到本轮统计。',
        f'- 已完成任务复用自：`{report["reuse_report"]}`；只运行尚未完成的任务，旧任务的原始运行时间见来源报告。' if report.get('reuse_report') else '- 本轮不复用先前评估。',
        f'- GPU：{report["allowed_gpus"] or "整卡空闲的 GPU"}；排除：`insert_hole`、`insert_tube`。',
        f'- 扩展规则：筛选完整完成且至少成功 1 次，才独立评估 {report["promote_episodes"]} 次；不混合两个阶段的统计。' if report['promote_episodes'] else '- 本轮仅运行指定次数，不另行自动扩展。',
        f'- 调试记录：{report.get("debug_record", False)}；原始观测采样间隔：{report.get("debug_snapshot_every", 25)} 个动作。',
        '- 初始化和运行异常不计为策略失败；未完成的任务不视为 0% 成功率。', '',
    ]
    if report['promote_episodes']:
        lines.extend([
            f'| 任务 | {report["episodes_per_task"]} 次筛选状态 | 成功 / 完成 | 成功率 | 扩展状态 | 扩展成功 / 完成 | 扩展成功率 |',
            '| --- | --- | --- | --- | --- | --- | --- |',
        ])
    else:
        lines.extend([
            '| 任务 | 状态 | 成功 / 已完成 | 成功率（已完成样本） | GPU |',
            '| --- | --- | --- | --- | --- |',
        ])
    for record in report['results']:
        followup = record.get('benchmark', {})
        rate = record.get('success_rate_percent')
        benchmark_rate = followup.get('success_rate_percent')
        fallback = '本轮禁用' if not report['promote_episodes'] else '待筛选' if record['status'] != 'completed' else '不满足扩展条件'
        if report['promote_episodes']:
            lines.append(f'| {record["task"]} | {record["status"]} | {record["successes"]}/{record["completed_episodes"]} | {"—" if rate is None else f"{rate:.2f}%"} | {followup.get("status", fallback)} | {followup.get("successes", 0)}/{followup.get("completed_episodes", 0)} | {"—" if benchmark_rate is None else f"{benchmark_rate:.2f}%"} |')
        else:
            lines.append(f'| {record["task"]} | {record["status"]} | {record["successes"]}/{record["completed_episodes"]} | {"—" if rate is None else f"{rate:.2f}%"} | {record.get("physical_gpu", "—")} |')
    lines.extend(['', '## 日志与结果目录', ''])
    for record in report['results']:
        for phase, details in (('筛选' if report['promote_episodes'] else '本轮', record), ('扩展', record.get('benchmark', {}))):
            for directory in details.get('result_directories', []):
                lines.append(f'- {record["task"]} {phase}：`{directory}`（含日志、metadata、视频' + ('和 debug/ 逐步记录）。' if report.get('debug_record') else '）。'))
            if details.get('simulator_log'):
                lines.append(f'- {record["task"]} {phase}仿真日志：`{details["simulator_log"]}`。')
            if details.get('excluded_error_seeds'):
                lines.append(f'- {record["task"]} {phase}异常种子：`{json.dumps(details["excluded_error_seeds"], ensure_ascii=False)}`。')
    lines.extend(['', f'完整明细：`{output.relative_to(ROOT) / "summary.json" if output.is_relative_to(ROOT) else output / "summary.json"}`；运行期间此文件每 30 秒更新，结束后保留最终状态。', ''])
    destinations = {output / 'results.md'}
    if report.get('results_markdown'):
        destinations.add(Path(report['results_markdown']))
    for destination in destinations:
        temporary = destination.with_name(destination.name + '.tmp')
        temporary.write_text('\n'.join(lines), encoding='utf-8')
        temporary.replace(destination)


def reuse_completed(report_path, episodes, start_seed):
    source = json.loads(report_path.read_text())
    reused = {}
    for record in source['results']:
        if record['task'] not in TASKS:
            continue
        completed = []
        for directory in record.get('result_directories', []):
            root = ROOT / directory
            metadata = json.loads((root / 'metadata.json').read_text())
            for seed, episode in metadata.items():
                if int(seed) >= start_seed and episode.get('result') in ('success', 'failed'):
                    completed.append((int(seed), episode, root))
        completed.sort(key=lambda item: item[0])
        if len(completed) < episodes:
            continue
        selected = completed[:episodes]
        successes = sum(episode['result'] == 'success' for seed, episode, root in selected)
        videos = []
        for seed, episode, root in selected:
            video = root / 'video' / f'{seed}_{episode["result"]}.mp4'
            if video.is_file():
                videos.append(str(video.relative_to(ROOT)))
        reused[record['task']] = {
            'task': record['task'],
            'status': 'completed',
            'completed_episodes': episodes,
            'successes': successes,
            'success_rate_percent': successes / episodes * 100,
            'reused_from': str(report_path.relative_to(ROOT)),
            'source_completed_episodes': len(completed),
            'checkpoint': record['checkpoint'],
            'artifact_sha256': record.get('artifact_sha256', {}),
            'physical_gpu': record.get('physical_gpu'),
            'simulator_log': record.get('simulator_log'),
            'excluded_error_seeds': record.get('excluded_error_seeds', []),
            'started_at': record.get('started_at'),
            'finished_at': record.get('finished_at'),
            'exit_code': record.get('exit_code'),
            'result_directories': record.get('result_directories', []),
            'selected_seeds': [seed for seed, episode, root in selected],
            'episodes': {str(seed): episode for seed, episode, root in selected},
            'videos': videos,
        }
    return reused


def stop_worker(worker):
    summary = worker['output'] / 'summary.json'
    if worker['process'].poll() is not None:
        return
    os.kill(worker['process'].pid, signal.SIGSTOP)
    if summary.is_file():
        report = json.loads(summary.read_text())
        for record in report['results']:
            pid = record.get('simulator_pid')
            if record['status'] == 'running' and pid and Path(f'/proc/{pid}/cmdline').is_file():
                command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
                parent = next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('PPid:')).split()[1]
                if int(parent) == worker['process'].pid and f'scripts/eval_policy.py {record["task"]} ' in command and os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
                    deadline = time.monotonic() + 20
                    while Path(f'/proc/{pid}').exists() and time.monotonic() < deadline:
                        state = next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('State:'))
                        if 'Z' in state:
                            break
                        time.sleep(1)
                    if Path(f'/proc/{pid}').exists():
                        state = next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('State:'))
                        if 'Z' not in state:
                            os.killpg(pid, signal.SIGKILL)
    os.kill(worker['process'].pid, signal.SIGTERM)
    os.kill(worker['process'].pid, signal.SIGCONT)
    worker['process'].wait(timeout=30)


def interrupt_scheduler(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description='Evaluate six HyperNet tasks on all currently available GPUs, one task per GPU.')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=1000000)
    parser.add_argument('--max-seed', type=int, default=1001999)
    parser.add_argument('--reuse-report', type=Path)
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--debug-record', action='store_true')
    parser.add_argument('--debug-snapshot-every', type=int, default=25)
    parser.add_argument('--min-memory-headroom-gib', type=float, default=8)
    parser.add_argument('--promote-episodes', type=int, default=0)
    parser.add_argument('--launch-spacing-seconds', type=int, default=60)
    parser.add_argument('--results-markdown', type=Path)
    parser.add_argument('--overwrite-results-markdown', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt_scheduler)
    if args.episodes < 1 or args.max_seed - args.start_seed + 1 < args.episodes:
        parser.error('Episode count must be positive and fit within the seed range.')
    if args.promote_episodes < 0 or (args.promote_episodes and args.promote_episodes <= args.episodes):
        parser.error('Promotion count must be zero or larger than the screening count.')
    if args.debug_snapshot_every < 1 or args.min_memory_headroom_gib <= 0:
        parser.error('Snapshot interval and memory headroom must be positive.')
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Tasks must not be duplicated.')
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'summary.json'
    if report_path.exists():
        parser.error(f'Refusing to overwrite {report_path}')
    results_markdown = args.results_markdown.resolve() if args.results_markdown else None
    if args.overwrite_results_markdown and results_markdown is None:
        parser.error('--overwrite-results-markdown requires --results-markdown.')
    if results_markdown is not None:
        if results_markdown.exists() and not args.overwrite_results_markdown:
            parser.error(f'Refusing to overwrite {results_markdown}')
        results_markdown.parent.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.runtime/hypernet-available-gpus.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('An available-GPU HyperNet scheduler is already running.')
        reused = reuse_completed(args.reuse_report.resolve(), args.episodes, args.start_seed) if args.reuse_report else {}
        reused = {task: record for task, record in reused.items() if task in args.tasks}
        if results_markdown is not None and results_markdown.exists():
            (output / 'results.previous.md').write_bytes(results_markdown.read_bytes())
        report = {
            'status': 'running',
            'pid': os.getpid(),
            'started_at': timestamp(),
            'episodes_per_task': args.episodes,
            'start_seed': args.start_seed,
            'max_seed': args.max_seed,
            'reuse_report': str(args.reuse_report) if args.reuse_report else None,
            'results_markdown': str(results_markdown) if results_markdown else None,
            'tasks': args.tasks,
            'debug_record': args.debug_record,
            'debug_snapshot_every': args.debug_snapshot_every,
            'min_memory_headroom_gib': args.min_memory_headroom_gib,
            'excluded_tasks': list(EXCLUDED_TASKS),
            'gpu_selection': 'Only GPUs without compute processes, with at least 20000 MiB free and at most 10% utilization.',
            'allowed_gpus': args.gpus,
            'promote_episodes': args.promote_episodes,
            'promotion_seed_start': args.start_seed + 10000,
            'physical_gpus_used': [],
            'results': [reused.get(task, {'task': task, 'status': 'pending', 'completed_episodes': 0, 'successes': 0}) for task in args.tasks],
        }
        pending = [(task, 'screening') for task in args.tasks if task not in reused]
        workers = {}
        promotion_scheduled = False
        last_launch = 0
        cpu_pool = sorted(os.sched_getaffinity(0))
        for task, record in reused.items():
            print(f'[{timestamp()}] REUSED {task}: {record["successes"]}/{args.episodes}', flush=True)
        save_results(output, report)
        try:
            while pending or workers:
                for gpu, worker in list(workers.items()):
                    summary = worker['output'] / 'summary.json'
                    if summary.is_file():
                        child = json.loads(summary.read_text())
                        if child['results']:
                            record = dict(child['results'][0])
                            record['physical_gpu'] = gpu
                            index = args.tasks.index(worker['task'])
                            if worker['phase'] == 'benchmark':
                                report['results'][index]['benchmark'] = record
                            else:
                                report['results'][index] = record
                    if worker['process'].poll() is not None:
                        record = report['results'][args.tasks.index(worker['task'])]
                        if worker['phase'] == 'benchmark':
                            record = record['benchmark']
                        if record['status'] not in ('completed', 'preflight_failed', 'evaluation_incomplete', 'low_disk_space', 'task_timeout', 'startup_timeout', 'progress_timeout'):
                            record['status'] = 'worker_error'
                        record['worker_exit_code'] = worker['process'].returncode
                        print(f'[{timestamp()}] FINISHED {worker["task"]} GPU {gpu}: {record["status"]}, {record["successes"]}/{record["completed_episodes"]}', flush=True)
                        del workers[gpu]
                if not pending and not workers and not promotion_scheduled:
                    promotion_scheduled = True
                    if args.promote_episodes:
                        pending = [(record['task'], 'benchmark') for record in report['results'] if record['status'] == 'completed' and record['successes'] > 0]
                        report['promoted_tasks'] = [task for task, phase in pending]
                        print(f'[{timestamp()}] PROMOTED: {report["promoted_tasks"]}', flush=True)
                candidates = [gpu for gpu in available_gpus(args.gpus) if gpu not in workers]
                for gpu in candidates:
                    if not pending:
                        break
                    if time.monotonic() - last_launch < args.launch_spacing_seconds or memory_headroom() < args.min_memory_headroom_gib * 1024**3:
                        break
                    task, phase = pending.pop(0)
                    episodes = args.episodes if phase == 'screening' else args.promote_episodes
                    seed_start = args.start_seed if phase == 'screening' else args.start_seed + 10000
                    child_output = output / (task if phase == 'screening' else f'{task}-benchmark')
                    child_output.mkdir()
                    log = child_output / 'runner.log'
                    command = [
                        sys.executable, '-u', 'scripts/eval_hypernet_suite.py', '--gpu', str(gpu),
                        '--tasks', task, '--episodes', str(episodes), '--start-seed', str(seed_start),
                        '--max-seed', str(seed_start + args.max_seed - args.start_seed), '--output', str(child_output),
                    ]
                    if args.debug_record:
                        command.extend(['--debug-record', '--debug-snapshot-every', str(args.debug_snapshot_every)])
                    gpu_slot = (args.gpus or candidates).index(gpu)
                    cpus = cpu_pool[gpu_slot * 8:(gpu_slot + 1) * 8] or cpu_pool[:8]
                    command = ['taskset', '--cpu-list', ','.join(map(str, cpus)), *command]
                    environment = os.environ.copy()
                    environment['UNIVTAC_SIM_THREADS'] = '8'
                    environment['UNIVTAC_NUM_THREADS'] = '1'
                    environment['OPENBLAS_NUM_THREADS'] = '1'
                    with log.open('w') as stream:
                        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                    workers[gpu] = {'task': task, 'phase': phase, 'process': process, 'output': child_output}
                    record = report['results'][args.tasks.index(task)]
                    if phase == 'benchmark':
                        record['benchmark'] = {'task': task, 'status': 'pending', 'completed_episodes': 0, 'successes': 0}
                        record = record['benchmark']
                    record.update(status='starting', physical_gpu=gpu, worker_pid=process.pid, worker_log=str(log.relative_to(ROOT)))
                    report['physical_gpus_used'] = sorted({*report['physical_gpus_used'], gpu})
                    last_launch = time.monotonic()
                    print(f'[{timestamp()}] START {task} {phase} on GPU {gpu}; target={episodes}; CPUs={cpus}', flush=True)
                report['active_tasks'] = {str(gpu): worker['task'] for gpu, worker in workers.items()}
                report['pending_tasks'] = [{'task': task, 'phase': phase} for task, phase in pending]
                report['memory_headroom_bytes'] = memory_headroom()
                save_results(output, report)
                if pending or workers:
                    time.sleep(30)
        except BaseException:
            for worker in workers.values():
                if worker['process'].poll() is None:
                    stop_worker(worker)
            report['status'] = 'interrupted'
            save_results(output, report)
            raise
        report['status'] = 'completed' if all(record['status'] == 'completed' and record.get('benchmark', {'status': 'completed'})['status'] == 'completed' for record in report['results']) else 'completed_with_errors'
        report['finished_at'] = timestamp()
        save_results(output, report)
        print(f'[{timestamp()}] SUITE {report["status"]}: {report["total_successes"]}/{report["total_completed_episodes"]}', flush=True)
        return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
