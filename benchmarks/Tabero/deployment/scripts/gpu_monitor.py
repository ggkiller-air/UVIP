import csv
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/root/Project/UVIP/benchmarks/Tabero/deployment')
running = True
def stop(*_):
    global running
    running = False
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
(ROOT / 'logs/gpu_monitor.pid').write_text(str(os.getpid()))
peaks = {}
with (ROOT / 'logs/gpu_samples.jsonl').open('a', buffering=1) as out:
    while running:
        start = time.monotonic()
        phase_path = ROOT / 'logs/phase.txt'
        phase = phase_path.read_text().strip() if phase_path.exists() else 'installation'
        try:
            gpus = list(csv.reader(subprocess.check_output([
                'nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'], text=True, timeout=8).splitlines()))
            procs = subprocess.check_output([
                'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
                '--format=csv,noheader,nounits'], text=True, timeout=8).splitlines()
            item = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'phase': phase, 'gpus': gpus, 'processes': procs}
            out.write(json.dumps(item) + '\n')
            for g in gpus:
                if int(g[0]) in (3, 4):
                    key = f'{phase}/gpu{g[0]}'
                    value = int(g[2])
                    if value > peaks.get(key, {}).get('used_mib', -1):
                        peaks[key] = {'used_mib': value, 'free_mib': int(g[3])-value,
                                      'uuid': g[1].strip(), 'utc': item['utc'], 'processes': procs}
            (ROOT / 'reports/gpu_peaks.json').write_text(json.dumps(peaks, indent=2))
        except Exception as exc:
            out.write(json.dumps({'phase': phase, 'error': repr(exc)}) + '\n')
        time.sleep(max(0.1, 1 - (time.monotonic()-start)))
