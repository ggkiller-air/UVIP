"""Freeze and queue E100 paper-input label diagnostics, never training a policy."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from omegaconf import OmegaConf

from scripts.manifeel.submit_partition_job import common_time_limit
from scripts.manifeel.generate_usb_utility_labels import fingerprint

ORIGINAL = Path('/data/wangzihao/experiments/manifeel/usb_native_dp_dropout_20261114_010906')
FILES = (
    'adavip/manifeel/usb_utility_labels.py',
    'scripts/manifeel/generate_usb_utility_labels.py',
    'scripts/manifeel/report_usb_utility_labels.py',
    'scripts/manifeel/submit_usb_utility_labels.py',
    'scripts/manifeel/gpu_memory_floor.py',
    'slurm/manifeel/usb_utility_labels.sbatch',
    'slurm/manifeel/report_usb_utility_labels.sbatch',
    'tests/test_usb_utility_labels.py',
)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    teachers, protocols, initializations, manifests = {}, [], [], []
    for rate in ('00', '05', '10', '20'):
        run = ORIGINAL/'runs'/f'usb_paper_drop{rate}_batch8_ep1000_seed42'
        cfg = OmegaConf.to_container(OmegaConf.load(run/'config.yaml'), resolve=True)
        checkpoint = run/'checkpoints/epoch100.ckpt'
        stat = checkpoint.stat()
        records = []
        with (run/'metrics.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['event'] == 'startup' or (row['event'] == 'epoch_complete' and row['epoch'] == 100):
                    records.append(row)
        startup = next(r for r in records if r['event'] == 'startup')
        assert any(r['event'] == 'epoch_complete' and r['global_step'] == 68700 for r in records)
        assert cfg['policy']['dropout_probability'] == int(rate)/100
        teachers[rate] = {'checkpoint': str(checkpoint), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                          'dropout': int(rate)/100, **startup['provenance']}
        initializations.append(startup['initial_state_sha256'])
        protocol = {key: value for key,value in cfg.items() if key not in ('name', 'output_dir', 'resume', 'runtime')}
        protocol['policy'] = dict(protocol['policy'])
        protocol['policy'].pop('dropout_probability')
        protocols.append(protocol)
        manifest = json.loads((run/'dataset_manifest.json').read_text())
        assert fingerprint(manifest) == startup['provenance']['dataset_sha256']
        manifests.append(manifest)
    assert all(p == protocols[0] for p in protocols)
    assert all(m == manifests[0] for m in manifests)
    assert len(set(initializations)) == 1
    assert len({t['normalizer_sha256'] for t in teachers.values()}) == 1
    source = root/'source'
    shutil.copytree(ORIGINAL/'source', source, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
    local = Path(__file__).resolve().parents[2]
    for name in FILES:
        if (source/name).exists():
            (source/name).unlink()
        shutil.copy2(local/name, source/name)
    hashes = []
    for path in sorted(source.rglob('*')):
        if path.is_file() and not path.is_symlink() and path.name != 'source.sha256':
            hashes.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(source)}')
    (source/'source.sha256').unlink(missing_ok=True)
    (source/'source.sha256').write_text('\n'.join(hashes)+'\n')
    for path in source.rglob('*'):
        if path.is_file() and not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)
    contract = {'version': 1, 'teachers': teachers, 'source_sha256': hashlib.sha256(
                (source/'source.sha256').read_bytes()).hexdigest(), 'seed': 20261115,
                'epoch': 100, 'weights': 'ema', 'K': 64, 'conditions': ['full', 'remove_vision', 'remove_tactile'],
                'window_counts': {'train': 5098, 'heldout': 128}, 'common_initialization': initializations[0],
                'original_source': str(ORIGINAL/'source'), 'overlay': list(FILES)}
    (root/'contract.json').write_text(json.dumps(contract, indent=2)+'\n')
    for name in ('preflight', 'drop00', 'drop05', 'drop10', 'drop20', 'comparison', 'evidence'):
        (root/name).mkdir()
    print(json.dumps({'prepared': str(root), 'source_files': len(hashes), 'contract': fingerprint(contract)}),flush=True)


def submit(root):
    registry = root/'submissions.json'
    if registry.exists():
        raise FileExistsError('Inspect existing registry; refusing duplicate submissions')
    limit, limits = common_time_limit()
    records = []

    def enqueue(mode, rate=None, dependencies=()):
        output = root/('drop'+rate if rate else mode)
        variables = {'LABEL_EXPERIMENT': str(root), 'LABEL_MODE': mode, 'LABEL_OUTPUT': str(output)}
        if rate:
            variables['LABEL_RATE'] = rate
        command = ['sbatch', '--parsable', '--account=overload', '--qos=overload',
                   '--job-name=usb_labels_e100_'+(rate or mode),
                   f'--output={output}/slurm-%j.out', f'--error={output}/slurm-%j.err',
                   '--export=ALL,'+','.join(f'{k}={v}' for k,v in variables.items())]
        if dependencies:
            command.append('--dependency=afterok:'+':'.join(dependencies))
        if mode == 'comparison':
            script = 'report_usb_utility_labels.sbatch'
        else:
            command += ['--partition=gpu,gpux', '--requeue',
                        '--time='+('01:00:00' if mode == 'preflight' else limit)]
            script = 'usb_utility_labels.sbatch'
        command.append(str(root/'source/slurm/manifeel'/script))
        record = {'mode': mode, 'rate': rate, 'command': command, 'partition_limits': limits}
        records.append(record)
        registry.write_text(json.dumps(records,indent=2)+'\n')
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        identity = result.stdout.strip().split(';')[0]
        if not identity.isdigit():
            raise RuntimeError(result.stdout)
        record['job_id'] = identity
        registry.write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(record),flush=True)
        return identity

    gate = enqueue('preflight')
    workers = [enqueue('generate', rate, [gate]) for rate in ('00','05','10','20')]
    enqueue('comparison', dependencies=workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--submit-prepared', action='store_true')
    args = parser.parse_args()
    root = args.experiment.resolve()
    if not args.submit_prepared:
        prepare(root)
    if not args.prepare_only:
        submit(root)


if __name__ == '__main__':
    main()
