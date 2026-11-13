"""Verified resumable HTTP range transfers; writes only the supplied manifest targets."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request

manifest = json.loads(Path(sys.argv[1]).read_text())
CHUNK = 4 * 1024 * 1024
lock = threading.Lock()
started = time.monotonic()
transferred = 0

def fetch(q):
    global transferred
    item, first, last = q
    path = Path(item['path'])
    chunks = path.with_name(path.name+'.chunks')
    chunks.mkdir(parents=True, exist_ok=True)
    marker = chunks / str(first)
    part = path.with_name(path.name+'.ranged')
    if marker.exists() and part.exists():
        return
    for attempt in range(8):
        try:
            request = urllib.request.Request(item['url'], headers={'Range': f'bytes={first}-{last}'})
            with urllib.request.urlopen(request, timeout=90) as response:
                content_range = response.headers.get('Content-Range', '')
                assert response.status == 206 and content_range.startswith(f'bytes {first}-{last}/'), (response.status, content_range)
                data = response.read(last-first+2)
            assert len(data) == last-first+1, (len(data), first, last)
            fd = os.open(part, os.O_WRONLY | os.O_CREAT, 0o644)
            try:
                written = os.pwrite(fd, data, first)
                assert written == len(data)
            finally:
                os.close(fd)
            marker.touch()
            with lock:
                transferred += len(data)
                print(f'CHUNK {path.name} {first}-{last} total_MB={transferred/1e6:.1f} MBps={transferred/1e6/(time.monotonic()-started):.2f}', flush=True)
            return
        except Exception as exc:
            print(f'RETRY {path.name} {first} {attempt} {exc!r}', flush=True)
            if attempt == 7:
                raise
            time.sleep(min(10, attempt+1))

todo = []
for item in manifest:
    path = Path(item['path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == item['size']:
        continue
    for first in range(0, item['size'], CHUNK):
        todo.append((item, first, min(item['size']-1, first+CHUNK-1)))
print('START', len(manifest), len(todo), 'chunks', flush=True)
with concurrent.futures.ThreadPoolExecutor(int(os.environ.get('DOWNLOAD_WORKERS', '48'))) as pool:
    list(pool.map(fetch, todo))
if '--no-finalize' in sys.argv:
    print('CHUNKS_COMPLETE', time.monotonic()-started, flush=True)
    sys.exit(0)
for item in manifest:
    path = Path(item['path'])
    part = path.with_name(path.name+'.ranged')
    current = part if part.exists() else path
    assert current.stat().st_size == item['size'], current
    hasher = hashlib.sha256()
    with current.open('rb') as stream:
        for data in iter(lambda: stream.read(8*1024*1024), b''):
            hasher.update(data)
    assert hasher.hexdigest() == item['sha256'], (current, hasher.hexdigest(), item['sha256'])
    if current != path:
        os.replace(current, path)
    print('VERIFIED', path, item['size'], flush=True)
print('COMPLETE', time.monotonic()-started, flush=True)
