import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import sys
import urllib.parse
import urllib.request

REPORT = Path('/root/Project/UVIP/benchmarks/Tabero/deployment/reports')
DEST = Path('/data/wangzihao/tabero_rtx/data')

def download(item):
    name, repo, revision, f = item
    rel = f['rfilename']
    dest = DEST / name / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = f['size']
    expected_hash = f.get('lfs', {}).get('sha256')
    def valid():
        if not dest.exists() or dest.stat().st_size != size:
            return False
        if expected_hash:
            h = hashlib.sha256()
            with dest.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b''):
                    h.update(chunk)
            return h.hexdigest() == expected_hash
        return True
    if valid():
        return {'file': str(dest), 'bytes': size, 'verified': True}
    base = os.environ.get('TABERO_DOWNLOAD_BASE', 'https://huggingface.co').rstrip('/')
    url = f'{base}/{repo}/resolve/{revision}/{urllib.parse.quote(rel)}'
    part = dest.with_name(dest.name + '.part')
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, part.open('wb') as stream:
                while chunk := response.read(8*1024*1024):
                    stream.write(chunk)
            os.replace(part, dest)
            if not valid():
                raise RuntimeError(f'size/hash mismatch: {dest}')
            print(f'OK {name} {rel} {size}', flush=True)
            return {'file': str(dest), 'bytes': size, 'sha256': expected_hash, 'verified': True}
        except Exception as exc:
            print(f'RETRY {attempt} {name} {rel}: {exc!r}', flush=True)
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

items = []
for name, repo in [('scene', 'datasets/NathanWu7/Isaaclab_Libero'),
                   ('tactile', 'datasets/china-sae-robotics/Tactile_Manipulation_Dataset'),
                   ('teacher', 'NathanWu7/pi0_lora_tacfield_tabero')]:
    if '--small-only' in sys.argv and name == 'teacher':
        continue
    if '--teacher-small-only' in sys.argv and name != 'teacher':
        continue
    manifest = json.loads((REPORT / f'{name}_hf_manifest.json').read_text())
    for f in manifest['siblings']:
        rel = f['rfilename']
        include = name == 'tactile'
        if name == 'scene':
            include = rel.startswith(('USD/', 'assembled_hdf5/'))
        elif name == 'teacher':
            include = '/49999/params/' in rel or '/49999/assets/' in rel or rel.startswith('norm_stats/')
        if include:
            if '--teacher-small-only' in sys.argv and f['size'] >= 100000000:
                continue
            items.append((name, repo, manifest['sha'], f))

with concurrent.futures.ThreadPoolExecutor(4) as pool:
    results = list(pool.map(download, items))
report_name = 'asset_download_verified.json'
if '--small-only' in sys.argv:
    report_name = 'asset_small_verified.json'
elif '--teacher-small-only' in sys.argv:
    report_name = 'teacher_small_verified.json'
(REPORT / report_name).write_text(json.dumps(results, indent=2))
print(f'COMPLETE files={len(results)} bytes={sum(x["bytes"] for x in results)}', flush=True)
