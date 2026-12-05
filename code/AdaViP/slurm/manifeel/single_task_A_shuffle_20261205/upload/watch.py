"""Publish atomically archived periodic checkpoints directly to ModelScope."""
import fcntl
import json
import os
import time
from datetime import datetime
from pathlib import Path

for key in list(os.environ):
    if key.lower().endswith('_proxy'):
        del os.environ[key]
os.environ['UPLOAD_ADAPTIVE_BATCH_SIZE'] = 'false'
os.environ['UPLOAD_COMMIT_BATCH_SIZE'] = '2'

from modelscope_hub.api import HubApi

WORK = Path(__file__).resolve().parent
ARCHIVE = Path('/data/wangzihao/archives/manifeel_drop05')
REPO = 'ggkiller/UVIP'
PREFIX = 'ManiFeel/single_task_wrist_and_shuffle_20261205'
SHUFFLES = ('power_plug_insertion', 'peg_insertion', 'gear_assembly', 'usb_insertion',
            'bulb_installation', 'nut_bolt_assembly', 'ball_sorting')


def emit(event, **fields):
    print(json.dumps(dict(at=datetime.now().astimezone().isoformat(), event=event, **fields)), flush=True)


def save(name, data):
    target = WORK / name
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    temp.replace(target)


def targets():
    files = {}
    for group, experiment, tasks, end, interval, subdir in (
        ('wrist_teachers', 'two_tasks_wrist_drop05_stage1_20261205', ('object_search', 'peg_reorientation'), 400, 50, 'teacher'),
        ('A_shuffle', 'single_task_A_shuffle_20261205', SHUFFLES, 200, 20, ''),
    ):
        for epoch in range(interval, end + 1, interval):
            for task in tasks:
                name = f'epoch{epoch}.ckpt'
                files[f'{PREFIX}/{group}/{task}/{name}'] = ARCHIVE / experiment / task / subdir / name
    return files


def sizes(api):
    entries = api.legacy.list_repo_files(REPO, 'model', revision='master', recursive=True, root=PREFIX)
    return {e['Path']: int(e['Size']) for e in entries
            if e['Type'] != 'tree' and e['Path'].startswith(PREFIX + '/')}


def watch():
    api = HubApi(endpoint='https://www.modelscope.cn')
    files = targets()
    assert len(files) == 86
    emit('watching', checkpoints=len(files), proxies=[k for k in os.environ if k.lower().endswith('_proxy')])
    while True:
        try:
            remote = sizes(api)
            ready = {key: path for key, path in files.items() if path.is_file() and path.stat().st_size > 0}
            conflicts = [key for key, path in ready.items() if key in remote and remote[key] != path.stat().st_size]
            if conflicts:
                emit('remote_size_conflict', paths=conflicts)
            verified = {key: remote[key] for key, path in ready.items() if remote.get(key) == path.stat().st_size}
            save('verified.json', verified)
            save('status.json', dict(expected=len(files), available=len(ready), verified=len(verified),
                                     updated=datetime.now().astimezone().isoformat(), conflicts=conflicts))
            if len(verified) == len(files):
                save('SUCCESS.json', dict(checkpoints=len(files), bytes=sum(verified.values())))
                emit('complete', count=len(files))
                return
            missing = [key for key in ready if key not in remote][:6]
            if missing:
                for key in missing:
                    target = WORK / 'stage' / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        os.link(ready[key], target)
                    if not target.samefile(ready[key]):
                        raise RuntimeError('Staged inode differs from archive: ' + key)
                emit('upload', files=missing)
                api.upload_folder(REPO, 'model', WORK / 'stage', path_in_repo='', revision='master',
                                  allow_patterns=missing, max_workers=4, use_cache=True, disable_tqdm=True,
                                  sync_remote_repo=False, commit_message='Add ManiFeel single-task periodic checkpoints')
                after = sizes(api)
                if not any(after.get(key) == ready[key].stat().st_size for key in missing):
                    raise RuntimeError('No new remote checkpoint confirmed')
                continue
        except Exception as error:
            emit('retry', error_type=type(error).__name__, message=str(error).split('?')[0][:400])
        time.sleep(60)


if __name__ == '__main__':
    with (WORK / 'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        watch()
