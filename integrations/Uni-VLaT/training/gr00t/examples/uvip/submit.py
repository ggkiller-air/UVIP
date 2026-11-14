"""Submit only the six Teachers after native GPU and real-data validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native-smoke-job',type=int,required=True)
    parser.add_argument('--cpu-validation-job',type=int,required=True)
    parser.add_argument('--native-gate-root',type=Path,required=True)
    parser.add_argument('--registry',type=Path,required=True)
    args=parser.parse_args()
    if args.registry.exists():
        raise ValueError('Submission registry exists; inspect it before creating another job series')
    source=args.source.resolve();output=args.output.resolve()
    scripts=source/'training/gr00t/examples/uvip'
    output.mkdir(parents=True,exist_ok=True)
    (output/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,UVIP_REPO=str(source),UVIP_OUTPUT_ROOT=str(output),UVIP_GATE_ROOT=str(output),
             UVIP_NATIVE_GATE_ROOT=str(args.native_gate_root.resolve()))
    registry={'source':str(source),'output':str(output),'jobs':[]}

    def submit(name,script,dependencies,gpus,formal,extra=()):
        cmd=['sbatch','--parsable','--job-name='+name,'--gres=gpu:'+str(gpus),
             '--account='+('yangyc' if formal else 'overload'),
             '--qos='+('user_wangzihao' if formal else 'overload'),
             '--dependency=afterok:'+':'.join(map(str,dependencies)),
             '--kill-on-invalid-dep=yes','--output='+str(output/'logs'/f'{name}-%j.out')]
        if gpus==1:
            cmd+=['--cpus-per-task=8','--mem=96G']
        job_env=dict(env,UVIP_GPUS=str(gpus))
        job_id=int(subprocess.check_output(cmd+[str(script),*map(str,extra)],env=job_env,text=True).strip().split(';')[0])
        registry['jobs'].append({'name':name,'job_id':job_id,'dependencies':dependencies,'gpus':gpus,'formal':formal})
        args.registry.parent.mkdir(parents=True,exist_ok=True)
        temporary=args.registry.with_suffix('.tmp')
        temporary.write_text(json.dumps(registry,indent=2)+'\n');temporary.replace(args.registry)
        print(name,job_id,flush=True)
        return job_id

    for recipe in sorted(scripts.glob('*.json')):
        name=recipe.stem
        submit(name+'_teacher',scripts/'stage.sbatch',
               [args.native_smoke_job,args.cpu_validation_job],4,True,(recipe,'teacher'))


if __name__=='__main__':main()
