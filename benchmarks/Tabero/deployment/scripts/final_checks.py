from pathlib import Path
import collections
import hashlib
import json
import os
import subprocess

root=Path('/root/Project/UVIP/benchmarks/Tabero/deployment')
destination=Path('/data/wangzihao/tabero_rtx/data')
source_checks=[]
for name in ['scene','tactile','teacher']:
    meta=json.loads((root/f'reports/{name}_hf_manifest.json').read_text())
    for f in meta['siblings']:
        rel=f['rfilename']
        include=name=='tactile' or (name=='scene' and rel.startswith(('USD/','assembled_hdf5/'))) or (
            name=='teacher' and ('/49999/params/' in rel or '/49999/assets/' in rel or rel.startswith('norm_stats/')))
        if not include:continue
        path=destination/name/rel
        assert path.stat().st_size==f['size'],path
        sha=hashlib.sha256()
        git=hashlib.sha1(f'blob {f["size"]}\0'.encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):
                sha.update(chunk);git.update(chunk)
        expected_lfs=f.get('lfs',{}).get('sha256')
        expected_git=f.get('blobId')
        if expected_lfs:assert sha.hexdigest()==expected_lfs,path
        elif expected_git:assert git.hexdigest()==expected_git,path
        source_checks.append({'group':name,'path':str(path),'bytes':f['size'],'sha256':sha.hexdigest(),
                              'verified_against':'HF LFS SHA256' if expected_lfs else 'HF Git blob SHA1',
                              'revision':meta['sha']})
assert len(source_checks)==219
(root/'reports/final_source_checksums.json').write_text(json.dumps(source_checks,indent=2))

validations={k:json.loads((root/f'artifacts/{k}/validation.json').read_text()) for k in ['firm','gentle']}
smoke=json.loads((root/'artifacts/sensor_minicase_single/validation.json').read_text())
assert smoke['passed']
for name,d in validations.items():
    assert d['episode_completed'] and d['success'] and d['end_reason']=='success',name
    assert d['all_actions_finite'] and d['all_forces_finite']
    assert d['video']['decoded_frames']==d['env_steps']
    assert (root/f'logs/{name}.exit').read_text().strip()=='0'
assert (root/'logs/sensor_minicase_single.exit').read_text().strip()=='0'
assert json.loads((root/'reports/policy_records_validation.json').read_text())['requests']==32

peaks=json.loads((root/'reports/gpu_peaks.json').read_text())
gpu_results={}
for gpu in [3,4]:
    chosen=[(phase,peaks[f'{phase}/gpu{gpu}']) for phase in [
        'firm','gentle','sensor_minicase_single_init','sensor_minicase_single_neutral','sensor_minicase_single_grasp']]
    phase,v=max(chosen,key=lambda p:p[1]['used_mib'])
    trial_phase,trial_peak=max(((k,v) for k,v in peaks.items() if k.endswith(f'/gpu{gpu}')),key=lambda p:p[1]['used_mib'])
    gpu_results[str(gpu)]={'uuid':v['uuid'],'valid_observed_peak_mib':v['used_mib'],'free_at_peak_mib':v['free_mib'],
                           'phase_at_peak':phase,'sample_interval_s':1,
                           'all_diagnostic_trials_peak_mib':trial_peak['used_mib'],
                           'all_diagnostic_trials_peak_phase':trial_phase}

def gpu_pid(phase,gpu):
    p=peaks[f'{phase}/gpu{gpu}'];return [int(line.split(',')[1].strip()) for line in p['processes'] if p['uuid'] in line]
pid_mapping={'server':{'container_pid':2684335,'nvml_pids':gpu_pid('firm',3),'gpu_uuid':gpu_results['3']['uuid']},
             'firm':{'nvml_pids':gpu_pid('firm',4),'gpu_uuid':gpu_results['4']['uuid']},
             'gentle':{'nvml_pids':gpu_pid('gentle',4),'gpu_uuid':gpu_results['4']['uuid']}}
server_env={}
for item in Path('/proc/2684335/environ').read_bytes().split(b'\0'):
    if b'=' in item:
        key,value=item.split(b'=',1)
        if key.decode() in ['CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','XLA_PYTHON_CLIENT_PREALLOCATE','OMP_NUM_THREADS']:
            server_env[key.decode()]=value.decode()
assert server_env['XLA_PYTHON_CLIENT_PREALLOCATE']=='false'
assert server_env['CUDA_VISIBLE_DEVICES']==gpu_results['3']['uuid']
assert '127.0.0.1:18018' in subprocess.check_output(['ss','-ltnp'],text=True)
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=p.read_bytes().split(b'\0')
    except OSError:continue
    assert b'/root/Project/UVIP/benchmarks/Tabero/deployment/scripts/sensor_smoke.py' not in args,p

baseline=json.loads((root/'reports/preflight.json').read_text())['processes'].splitlines()[1:]
current=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True).splitlines()
baseline_ids={(line.split(',')[0].strip(),line.split(',')[1].strip()) for line in baseline if line.strip()}
current_ids={(line.split(',')[0].strip(),line.split(',')[1].strip()) for line in current if line.strip()}
assert baseline_ids<=current_ids,(baseline_ids-current_ids)

startup_messages=[]
for name in ['sensor_minicase_single','firm','gentle']:
    for line in (root/f'logs/{name}.log').read_text().splitlines():
        if '[Error]' in line:startup_messages.append({'log':name,'message':line})
assert all('GLInteropContext::init: carb::windowing is not available' in row['message'] for row in startup_messages)
final={'functional_validation_passed':True,'zero_error_log_requirement_passed':False,
       'remaining_startup_messages':startup_messages,'profile':'minicase_k09 / Sim5.0 + Lab2.2 with recorded compatibility patches',
       'mode':'two separate RTX3090 GPUs, localhost only','gpu_results':gpu_results,'pid_mapping':pid_mapping,
       'server_environment':server_env,'existing_gpu_jobs_preserved':True,'single_card_24g_tested':False,
       'sensor':smoke,'rollouts':validations,'source_files_verified':len(source_checks),
       'source_bytes':sum(x['bytes'] for x in source_checks),'oom_in_valid_runs':False}
(root/'reports/final_validation.json').write_text(json.dumps(final,indent=2))
print(json.dumps({'functional_validation_passed':True,'zero_error_log_requirement_passed':False,
                  'rollouts':{k:{'success':v['success'],'steps':v['env_steps']} for k,v in validations.items()},
                  'gpu_results':gpu_results,'pid_mapping':pid_mapping,'source_files_verified':len(source_checks)},indent=2))
