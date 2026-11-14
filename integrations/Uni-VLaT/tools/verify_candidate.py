"""Validate source checksums, Python syntax, and task configurations."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    tracked=set(filter(None, subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')))
    covered={row['path'] for row in manifest['files']} | {'SOURCE_MANIFEST.json','SHA256SUMS'}
    assert tracked==covered, {'missing_from_manifest':sorted(tracked-covered),'untracked_manifest_entries':sorted(covered-tracked)}
    checked=0
    shells=0
    for row in manifest['files']:
        path=ROOT/row['path']
        assert path.is_file() and not path.is_symlink(), row['path']
        data=path.read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['sha256'], row['path']
        if path.suffix=='.py': ast.parse(data,filename=row['path'])
        if path.suffix=='.sh':
            subprocess.run(['bash','-n',str(path)],check=True)
            shells+=1
        if path.name=='pyproject.toml':
            project=tomllib.loads(data.decode()).get('project',{})
            readme=project.get('readme')
            if isinstance(readme,dict): readme=readme.get('file')
            if readme: assert (path.parent/readme).is_file(),f'Missing package README: {path}'
        checked+=1
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    for path in [ROOT/'README.md',ROOT/'THIRD_PARTY_NOTICES.md',*sorted((ROOT/'docs').glob('*.md'))]:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in target and not target.startswith('#'):
                assert (path.parent/target.split('#',1)[0]).exists(),f'Broken link: {path}: {target}'
    contracts=[]
    for path in sorted((ROOT/'adapters/experiment_configs').glob('*/training_contract.json')):
        cfg=json.loads(path.read_text())
        assert cfg['prediction_targets']==dict(tactile='absolute',state='absolute',vision='absolute'),path.name
        assert cfg['physical_hands_installed'] is False
        assert cfg['state_dim']==46 and cfg['action_dim']==78 and cfg['executed_motion_dim']==64
        assert [cfg['lambda_'+k] for k in ('tactile','state','vision')]==[.05,.005,.005]
        assert cfg['tactile_history_offsets']==[-3,-2,-1,0] and cfg['future_offsets']==[1,2,3,4]
        contracts.append(cfg['task'])
    assert len(contracts)==5
    assert (ROOT/'training/rdt/models/rdt_runner.py').is_file()
    print(json.dumps(dict(source_files_verified=checked,historical_contract_tasks=contracts,
        source_syntax_checked=True,shell_scripts_checked=shells,
        training_smoke_run=False,robot_connected=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
