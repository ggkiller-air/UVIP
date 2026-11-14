#!/usr/bin/env python3
"""Check maintained source paths and report locally available dependencies."""

import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    required = [
        'code/AdaViP/adavip/__init__.py',
        'benchmarks/UniVTAC/repo/scripts/eval_policy.py',
        'benchmarks/Tabero/deployment/Tabero',
        'benchmarks/Tabero/deployment/Tabero-VTLA',
        'integrations/OpenViTac/README.md',
        'integrations/Uni-VLaT/training/gr00t/gr00t/uvip/launch.py',
        'docs/results.md',
    ]
    missing = [name for name in required if not (root / name).exists()]
    for name in missing:
        print(f'MISSING SOURCE: {name}')
    lock = json.loads((root / 'dependencies/lock.json').read_text())
    absent = []
    for item in lock['repositories']:
        path = root / item['path']
        print(f'{"PRESENT" if path.is_dir() else "MISSING DEPENDENCY"}: {item["path"]}')
        if not path.is_dir():
            absent.append(item['path'])
    print(f'Source entries: {len(required) - len(missing)}/{len(required)}; '
          f'dependency directories: {len(lock["repositories"]) - len(absent)}/'
          f'{len(lock["repositories"])}.')
    print('Directory checks do not verify dependency revisions, environments or GPU simulation.')
    raise SystemExit(1 if missing or absent else 0)


if __name__ == '__main__':
    main()
