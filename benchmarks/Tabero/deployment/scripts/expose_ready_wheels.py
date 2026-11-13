"""Hash complete ranged files, expose hardlinks without disturbing queued resumable reads."""
import hashlib
import json
import os
from pathlib import Path
import sys

items = json.loads(Path(sys.argv[1]).read_text())
complete = 0
for item in items:
    path = Path(item['path'])
    part = path.with_name(path.name+'.ranged')
    chunks = path.with_name(path.name+'.chunks')
    if path.exists() and path.stat().st_size == item['size']:
        complete += 1
        continue
    expected = (item['size']+4*1024*1024-1)//(4*1024*1024)
    count = len(list(chunks.iterdir())) if chunks.exists() else 0
    if count != expected or not part.exists() or part.stat().st_size != item['size']:
        print('PENDING', path.name, count, expected, flush=True)
        continue
    hasher = hashlib.sha256()
    with part.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            hasher.update(chunk)
    assert hasher.hexdigest() == item['sha256'], path
    os.link(part, path)
    print('EXPOSED_VERIFIED', path.name, item['size'], flush=True)
    complete += 1
print('COMPLETE_WHEELS', complete, len(items), flush=True)
sys.exit(0 if complete == len(items) else 2)
