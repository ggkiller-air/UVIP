#!/usr/bin/env python3
"""Preview or repair old workspace paths in existing environment metadata/links."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


LAYOUT = {
    'AdaViP': 'code/AdaViP',
    'UniVTAC': 'benchmarks/UniVTAC/repo',
    'OpenViTac': 'integrations/OpenViTac',
    'tabero_rtx_deploy': 'benchmarks/Tabero/deployment',
    'checkpoints': 'checkpoints',
}
PRUNE = {'.git', '.git-history', '.local', '__pycache__', 'cache', '.cache',
         'datasets', 'models', 'checkpoints', 'videos', 'data', 'wandb',
         'node_modules', 'extscache', 'exts', 'kit', 'include', 'share'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-project-root', required=True, type=Path)
    parser.add_argument('--workspace', type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', action='append', type=Path, default=[])
    parser.add_argument('--runtime-root', action='append', type=Path, default=[])
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    old_root = args.old_project_root.absolute()
    mapping = [(str(old_root / old), str(workspace / new))
               for old, new in LAYOUT.items()]

    def replace(text):
        for old, new in mapping:
            # AdaViP-main and AdaViP-c-teacher-residual are separate worktrees,
            # not children of AdaViP. Only replace complete path components.
            text = re.sub(re.escape(old) + r"(?=$|[/\s\"':;}])",
                          lambda match: new, text)
        return text

    changes = []
    candidates = set()
    # Local runtime launchers and driver manifests also embed installation paths.
    for relative in LAYOUT.values():
        runtime = workspace / relative / '.runtime'
        candidates.update(runtime.glob('*.sh'))
        candidates.update(runtime.glob('*.py'))
        candidates.update(runtime.glob('*icd*.json'))
    for env in args.environment:
        if not env.is_dir():
            parser.error(f'Environment does not exist: {env}')
        candidates.update((env / 'bin').glob('*'))
        candidates.update(env.glob('pyvenv.cfg'))
        for site in env.glob('lib/python*/site-packages'):
            for pattern in ('*.pth', '*.egg-link', '__editable__*.py',
                            '*.dist-info/direct_url.json'):
                candidates.update(site.glob(pattern))
    for path in sorted(candidates):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
            continue
        try:
            text = path.read_text()
        except UnicodeError:
            continue
        if '\0' in text:
            continue
        updated = replace(text)
        if updated != text:
            changes.append((path, 'file', text, updated))

    seen = set()
    for root in [workspace, *args.environment, *args.runtime_root]:
        if not root.is_dir():
            parser.error(f'Scan root does not exist: {root}')
        for base, directories, files in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if name not in PRUNE]
            for name in directories + files:
                path = Path(base, name)
                if path in seen or not path.is_symlink():
                    continue
                seen.add(path)
                target = os.readlink(path)
                # Relative links within an intact moved repository need no repair.
                updated = replace(target) if os.path.isabs(target) else target
                if updated != target:
                    if Path(updated).absolute() == path.absolute():
                        # An asset link back to a retained tree would become a
                        # self-reference. Keep it until that asset is moved.
                        print(f'RETAIN external asset link: {path} -> {target}')
                        continue
                    if not Path(updated).exists():
                        parser.error(f'Replacement target is missing: {updated}')
                    changes.append((path, 'symlink', target, updated))

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    backup = workspace / '.local' / 'path-repair' / stamp
    journal = []
    if args.apply and changes:
        backup.mkdir(parents=True)
    for index, (path, kind, before, after) in enumerate(changes):
        print(f'{"APPLY" if args.apply else "PREVIEW"} {kind}: {path}')
        if not args.apply:
            continue
        record = {'path': str(path), 'kind': kind, 'backup': str(index)}
        (backup / str(index)).write_text(before)
        # Write the recovery record before mutating this path.
        journal.append(record)
        (backup / 'manifest.json').write_text(json.dumps(journal, indent=2) + '\n')
        if kind == 'symlink':
            temporary = path.with_name(path.name + '.uvip-rebind')
            if os.path.lexists(temporary):
                raise FileExistsError(temporary)
            temporary.symlink_to(after)
            os.replace(temporary, path)
        else:
            path.write_text(after)
    print(f'{len(changes)} path updates; ' +
          (f'backup: {backup}' if args.apply and changes else 'no files changed'))


if __name__ == '__main__':
    main()
