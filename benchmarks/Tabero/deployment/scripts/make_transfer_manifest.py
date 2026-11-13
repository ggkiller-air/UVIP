import concurrent.futures
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import time

root = Path('/root/Project/UVIP/benchmarks/Tabero/deployment')
wheels = Path('/data/wangzihao/tabero_rtx/wheels')
selected = {}
for kind, resolved, installing in [
    ('sim', 'resolve_sim.log', 'install_sim.log'),
    ('model', 'resolve_model.log', 'install_model_dependencies.log'),
]:
    versions = dict(re.findall(r'^ \+ ([\w.-]+)==([^\s]+)', (root/'logs'/resolved).read_text(), re.M))
    log = (root/'logs'/installing).read_text()
    finished = set(re.findall(r'^ Downloaded ([\w.-]+)', log, re.M))
    for name, size, unit in re.findall(r'^Downloading ([\w.-]+) \(([\d.]+)([MG]iB)\)', log, re.M):
        mb = float(size)*(1024 if unit == 'GiB' else 1)
        if mb >= 100 and name not in finished and name in versions:
            selected[(name, versions[name])] = True

def get_one(q):
    name, version = q
    if name.startswith('isaacsim-extscache'):
        url = f'https://pypi.nvidia.com/{name}/{name.replace("-", "_")}-{version}-cp311-none-manylinux_2_35_x86_64.whl'
        req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
        with urllib.request.urlopen(req, timeout=30) as response:
            size = int(response.headers['Content-Range'].split('/')[-1])
        index = urllib.request.urlopen(f'https://pypi.nvidia.com/{name}/', timeout=30).read().decode()
        basename = url.rsplit('/', 1)[-1]
        sha = re.search(re.escape(basename)+r'#sha256=([a-f0-9]+)', index).group(1)
    else:
        meta = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30))
        choices = [f for f in meta['urls'] if f['filename'].endswith('.whl') and
                   ('manylinux' in f['filename'] or 'linux_x86_64' in f['filename']) and
                   'x86_64' in f['filename'] and ('cp311' in f['filename'] or 'py3-' in f['filename'])]
        assert choices, (name, version)
        f = choices[0]
        url, size, sha = f['url'], f['size'], f['digests']['sha256']
        basename = f['filename']
    print(name, version, round(size/1e6), flush=True)
    return {'url': url, 'size': size, 'sha256': sha, 'path': str(wheels/basename)}

def retry(q):
    for attempt in range(6):
        try:
            return get_one(q)
        except Exception as exc:
            print('METADATA_RETRY', q, attempt, repr(exc), flush=True)
            if attempt == 5:
                raise
            time.sleep(1+attempt)

with concurrent.futures.ThreadPoolExecutor(6) as pool:
    items = list(pool.map(retry, selected))
(root/'reports/wheel_transfer_manifest.json').write_text(json.dumps(items, indent=2))
print('TOTAL_GB', sum(x['size'] for x in items)/1e9, flush=True)
