"""Submit only six native/taconly Teachers after real-data CPU validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    registry=out/'registry.json'
    if registry.exists():raise ValueError('Existing registry; inspect before resubmitting')
    scripts=source/'training/gr00t/examples/uvip'
    recipes=sorted((scripts/'taconly').glob('*.json'))
    assert len(recipes)==6
    (out/'logs').mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,UVIP_REPO=str(source),UVIP_OUTPUT_ROOT=str(out),UVIP_GATE_ROOT=str(out),
             UVIP_GPUS='4',UVIP_ARCHIVE_ROOT='/data/wangzihao/archives/univlat_uvip/'+out.name)
    records={'source':str(source),'output':str(out),'suite':'native_taconly_v1','jobs':[]}
    def submit(name,script,formal,dep=None,extra=()):
        cmd=['sbatch','--parsable','--job-name='+name,'--gres=gpu:4',
             '--account='+('yangyc' if formal else 'overload'),
             '--qos='+('user_wangzihao' if formal else 'overload'),
             '--output='+str(out/'logs'/(name+'-%j.out'))]
        if dep:cmd+=['--dependency=afterok:'+str(dep),'--kill-on-invalid-dep=yes']
        jid=int(subprocess.check_output(cmd+[str(script),*map(str,extra)],env=env,text=True).strip().split(';')[0])
        records['jobs'].append({'job_id':jid,'name':name,'gpus':4,'formal':formal,'dependency':dep})
        tmp=registry.with_suffix('.tmp');tmp.write_text(json.dumps(records,indent=2)+'\n');tmp.replace(registry)
        print(name,jid,flush=True);return jid
    validation=json.loads((out/'cpu_validation.json').read_text())
    if not validation.get('complete'):raise ValueError('CPU validation has not completed')
    for recipe in recipes:
        submit(recipe.stem+'_teacher',scripts/'stage.sbatch',True,None,(recipe,'teacher'))


if __name__=='__main__':main()
