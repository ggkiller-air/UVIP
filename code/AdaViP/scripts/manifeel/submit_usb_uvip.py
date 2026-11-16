"""Freeze and submit the 12 user-specified USB UVIP cells with per-cell smoke gates."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from omegaconf import OmegaConf
from scripts.manifeel.train_usb_uvip import make_config
from scripts.manifeel.submit_partition_job import common_time_limit

OVERLAY = ('adavip/manifeel/usb_uvip.py', 'adavip/manifeel/single_task_teacher_workspace.py',
           'scripts/manifeel/train_usb_uvip.py', 'scripts/manifeel/submit_usb_uvip.py',
           'slurm/manifeel/train_usb_uvip.sbatch', 'scripts/manifeel/run_usb_uvip_step.sh',
           'tests/test_usb_uvip.py')


def prepare(root):
    """Retain existing teacher/label snapshots and freeze a new independently auditable source."""
    source = root/'source'
    original = Path('/data/wangzihao/experiments/manifeel/usb_paper_e100_utility_k64_20261115/source')
    shutil.copytree(original, source, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
    local = Path(__file__).resolve().parents[2]
    for name in OVERLAY:
        (source/name).unlink(missing_ok=True)
        shutil.copy2(local/name,source/name)
    (source/'source.sha256').unlink()
    hashes = []
    for p in sorted(source.rglob('*')):
        if p.is_file() and not p.is_symlink():
            hashes.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(source)}')
    (source/'source.sha256').write_text('\n'.join(hashes)+'\n')
    for p in source.rglob('*'):
        if p.is_file() and not p.is_symlink(): p.chmod(p.stat().st_mode & ~0o222)
    configs = root/'configs'
    configs.mkdir(exist_ok=True)
    for rate in ('05','20'):
        for variant in 'ABCDEF':
            key = f'{variant}_teacher{rate}'
            output = root/'runs'/key
            archive = Path('/data/wangzihao/archives/manifeel_usb_uvip')/root.name/key
            cfg = make_config(variant,rate,output,archive)
            OmegaConf.save(cfg,configs/f'{key}.yaml')
    (root/'protocol.json').write_text(json.dumps({'teacher_rates':['05','20'], 'variants':list('ABCDEF'),
        'schedule_epochs':1000,'stop_after_epochs':200,'checkpoint_interval_epochs':20,
        'utility_warmup_epochs':{'A':1,'B':0,'C':1,'D':0,'E':0,'F':1},
        'teacher_transfer':'EMA ResNets only','action_head':'fresh','optimizer_and_schedule':'fresh',
        'batch_size':8,'base_lr':8e-5,'source_sha256':hashlib.sha256((source/'source.sha256').read_bytes()).hexdigest(),
        'training_windows':5098,'heldout_windows':128,'utility_weight':.05,
        'utility_scaling':'common pooled training-only RMS, 05 and20',
        'head':'256D history tokens; four-head cross-attention for ABCD; MLP for EF',
        'warmup_counts_toward_stop':True},indent=2)+'\n')


def submit(root,mode):
    """Persist each scheduler receipt immediately and reject duplicate submissions."""
    registry = root/f'{mode}_submissions.json'
    if registry.exists(): raise FileExistsError(registry)
    limit,limits = common_time_limit()
    gates = json.loads((root/'smoke_submissions.json').read_text()) if mode == 'train' else []
    if mode == 'train':
        retries = root/'smoke_retries.json'
        replacements = {r['key']: r for r in json.loads(retries.read_text())} if retries.exists() else {}
        gates = [replacements.get(g['key'], g) for g in gates]
        digest = hashlib.sha256((root/'source/source.sha256').read_bytes()).hexdigest()
        for gate in gates:
            marker = json.loads((root/'smoke'/gate['key']/'PASS.json').read_text())
            if not marker['passed'] or marker['source_sha256'] != digest:
                raise ValueError('Missing matching GPU preflight')
    receipts = []
    for rate in ('05','20'):
        for variant in 'ABCDEF':
            key = f'{variant}_teacher{rate}'
            output = root/('smoke' if mode == 'smoke' else 'runs')/key
            output.mkdir(parents=True,exist_ok=True)
            archive = Path('/data/wangzihao/archives/manifeel_usb_uvip')/root.name/key
            env = {'USB_SOURCE':str(root/'source'),'USB_OUTPUT':str(output),'USB_VARIANT':variant,
                   'USB_RATE':rate,'USB_MODE':mode,'USB_GATE':str(root/'smoke'/key),'USB_ARCHIVE':str(archive)}
            command = ['sbatch','--parsable','--partition=gpu,gpux','--requeue',
                       '--account='+('overload' if mode=='smoke' else 'yangyc'),
                       '--qos='+('overload' if mode=='smoke' else 'user_wangzihao'),
                       '--time='+('01:00:00' if mode=='smoke' else limit),
                       '--job-name=usb_uvip_'+key+('_smoke' if mode=='smoke' else '_e200'),
                       f'--output={output}/slurm-%j.out',f'--error={output}/slurm-%j.err',
                       '--export=ALL,'+','.join(f'{k}={v}' for k,v in env.items())]
            if mode == 'train':
                gate = next(g for g in gates if g['key']==key)
                command.append('--dependency=afterok:'+gate['job_id'])
            command.append(str(root/'source/slurm/manifeel/train_usb_uvip.sbatch'))
            record = {'key':key,'command':command,'partition_limits':limits}
            receipts.append(record)
            registry.write_text(json.dumps(receipts,indent=2)+'\n')
            result = subprocess.run(command,capture_output=True,text=True,check=True)
            job_id = result.stdout.strip().split(';')[0]
            assert job_id.isdigit()
            record['job_id'] = job_id
            registry.write_text(json.dumps(receipts,indent=2)+'\n')
            print(key,job_id,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mode',choices=('prepare','smoke','train'),required=True)
    args = parser.parse_args()
    prepare(args.root.resolve()) if args.mode=='prepare' else submit(args.root.resolve(),args.mode)
