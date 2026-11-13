import concurrent.futures
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote


def main():
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    lfs_executable = shutil.which('git-lfs')
    if lfs_executable is None:
        raise RuntimeError('git-lfs is required; activate scripts/server_env.sh first.')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    tracked = subprocess.check_output([
        'git', 'ls-files', '-z', '--',
        'third_party/TacEx/source/tacex_assets/tacex_assets/data',
    ]).decode().split('\0')
    records = []
    for filename in tracked:
        if not filename or Path(filename).stat().st_size > 512:
            continue
        try:
            text = Path(filename).read_text()
        except UnicodeError:
            continue
        if not text.startswith('version https://git-lfs.github.com/spec/v1\n'):
            continue
        records.append({
            'path': filename,
            'sha256': text.split('oid sha256:')[1].splitlines()[0],
            'size': int(text.split('size ')[1].splitlines()[0]),
        })
    if not records:
        print('No unresolved simulator-asset LFS pointers.')
        return
    download_size = sum(record['size'] for record in records)
    if shutil.disk_usage(root).free - download_size * 2 < 100 * 1024**3:
        raise RuntimeError('Asset download and LFS cache would leave less than 100 GiB free.')
    for operation in ['process', 'clean', 'smudge']:
        suffix = 'filter-process' if operation == 'process' else f'{operation} -- %f'
        subprocess.run(['git', 'config', '--local', f'filter.lfs.{operation}', f'{shlex.quote(lfs_executable)} {suffix}'], check=True)
    subprocess.run(['git', 'config', '--local', 'filter.lfs.required', 'true'], check=True)
    attributes = Path(subprocess.check_output(['git', 'rev-parse', '--git-path', 'info/attributes'], text=True).strip())
    attributes.parent.mkdir(parents=True, exist_ok=True)
    existing = attributes.read_text().splitlines() if attributes.exists() else []
    with attributes.open('a') as handle:
        for record in records:
            entry = f'{json.dumps(record["path"])} filter=lfs diff=lfs merge=lfs -text'
            if entry not in existing:
                handle.write(entry + '\n')
    temporary_root = root / '.runtime/tmp'
    temporary_root.mkdir(parents=True, exist_ok=True)

    def fetch(record):
        target = root / record['path']
        descriptor, filename = tempfile.mkstemp(dir=temporary_root)
        os.close(descriptor)
        temporary = Path(filename)
        try:
            url = f'https://media.githubusercontent.com/media/univtac/UniVTAC/{revision}/{quote(record["path"])}'
            subprocess.run([
                'curl', '--fail', '--location', '--silent', '--show-error',
                '--retry', '4', '--retry-all-errors', '--connect-timeout', '30',
                '--max-time', '300', url, '--output', str(temporary),
            ], check=True)
            checksum = hashlib.sha256()
            with temporary.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    checksum.update(block)
            if temporary.stat().st_size != record['size'] or checksum.hexdigest() != record['sha256']:
                raise RuntimeError(f'Asset size or SHA-256 mismatch: {record["path"]}')
            temporary.chmod(stat.S_IMODE(target.stat().st_mode))
            temporary.replace(target)
            return record
        finally:
            temporary.unlink(missing_ok=True)

    print(f'Fetching {len(records)} verified simulator assets ({download_size / 1e6:.1f} MB).', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        completed = list(executor.map(fetch, records))
    unchanged_paths = []
    for record in completed:
        filename = record['path']
        indexed = subprocess.check_output(['git', 'ls-files', '-s', '--', filename], text=True).split()[1]
        cleaned = subprocess.check_output(['git', 'hash-object', f'--path={filename}', filename], text=True).strip()
        if indexed == cleaned:
            unchanged_paths.append(filename)
    if unchanged_paths:
        subprocess.run(['git', 'add', '--', *unchanged_paths], check=True)
    manifest = root / '.runtime/server-assets-manifest.json'
    manifest.write_text(json.dumps({'revision': revision, 'files': completed}, indent=2) + '\n')
    print(f'Hydrated {len(completed)} simulator assets; no demonstration data downloaded.')


if __name__ == '__main__':
    main()
