#!/usr/bin/env python3
"""Bounded autonomous capture, matched-noise replay and geometric intervention queue."""
import argparse,fcntl,json,math,os,signal,subprocess,time,traceback
from pathlib import Path

def atomic(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def stat(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    except FileNotFoundError:return None
def alive(j):
    s=stat(j.get('pid',0));return bool(s and s[0]!='Z' and s[19]==j.get('start_ticks'))
def build(out,c):
    first=json.loads((out/'preflight_job.json').read_text());jobs=[first]
    for seed in c['seeds']:
        for task in c['tasks']:
            ident=f'capture_{task}_{seed}'
            if ident!=first['id']:jobs.append(dict(id=ident,kind='capture',task=task,seed=seed,mode='full',state='pending',attempt=0))
    for seed in c['seeds']:
        for task in c['tasks']:jobs.append(dict(id=f'replay_{task}_{seed}',kind='replay',task=task,seed=seed,mode='counterfactual',state='pending',attempt=0))
    for mode in c['modes']:
        for seed in c['seeds']:
            for task in c['gated_tasks']:jobs.append(dict(id=f'{mode}_{task}_{seed}',kind='gated',task=task,seed=seed,mode=mode,state='pending',attempt=0))
    return jobs

def check(j,c):
    d=Path(j['output'])
    if j['kind']=='replay':
        p=d/'COMPLETE.json'
        if not p.exists():return None
        r=json.loads(p.read_text());assert r['state']=='complete' and r['all_repeat_checks_passed'] and r['captures']==len(c['capture_decisions'])
        audits=json.loads((d/'repeat_audits.json').read_text());assert len(audits)==len(c['capture_decisions'])*len(c['replay_noise_seeds'])
        return dict(captures=r['captures'],source=str(d),repeat_checks=r['full_repeat_checks'])
    if not (d/'MECHANISM_COMPLETE.json').exists():return None
    r=json.loads((d/'MECHANISM_COMPLETE.json').read_text());e=json.loads((d/'evaluation.json').read_text());m=json.loads((d/'rollout_metrics.json').read_text());pair=json.loads((d/'initial_pair_audit.json').read_text())
    assert r['checks']['finite'] and r['checks']['intervention_verified'] and r['audit']['native_conditioning_bitwise_equal'] and pair['bitwise_equal']
    assert e['checkpoint']==c['checkpoint'] and e['test_start_seed']==e['policy_seed']==j['seed'] and e['n_test']==10 and e['task_id']==j['task']
    assert e['checkpoint_metadata']['global_step']==816000 and e['checkpoint_metadata']['weights']=='ema'
    assert m['executed_steps']==500 and m['metric_disagreements']==0 and not m['any_timeout'] and math.isclose(e['test/mean_score'],m['successes']/10,abs_tol=1e-6)
    if j['kind']=='capture':assert r['capture_count']==len(c['capture_decisions'])
    return dict(source=str(d),episodes=10,successes=m['successes'],outcomes=m['per_environment_success'],triggered_episodes=r['triggered_episodes'],active_decisions=r['active_decisions'],eligible_decisions=r['eligible_decisions'])

def launch(j,gpu,out,c,lookup):
    sub='replays' if j['kind']=='replay' else 'runs'
    suffix='' if j['attempt']==0 else f"_attempt{j['attempt']}"
    d=out/sub/(j['id']+suffix);log=out/'logs'/(j['id']+suffix+'.log')
    capture=lookup[f"capture_{j['task']}_{j['seed']}"]
    if j['kind']=='replay':
        cmd=['bash',c['source']+'/scripts/manifeel/replay_l1_counterfactual.sh','--checkpoint',c['checkpoint'],'--captures-dir',capture['output']+'/captures','--calibration',c['calibrations'][j['task']],'--output-dir',str(d),'--task-id',j['task'],'--device',f'cuda:{gpu}','--batch-size','10','--max-captures','9','--noise-seeds','13','29','--verify-native']
    else:
        ref=c['references'][f"{j['task']}_{j['seed']}"] if j['kind']=='capture' else capture['output']
        cmd=['bash',c['source']+'/scripts/manifeel/eval_l1_mechanisms.sh','--mechanism-mode',j['mode'],'--checkpoint',c['checkpoint'],'--output-dir',str(d),'--task-embedding-path',c['task_embedding_path'],'--device',f'cuda:{gpu}','--task-id',j['task'],'--weights','ema','--n-test','10','--n-test-vis','0','--max-steps','500','--test-start-seed',str(j['seed']),'--policy-seed',str(j['seed']),'--paired-audit','--initial-reference',ref]
        if j['kind']=='capture':cmd.append('--capture-states')
        else:cmd.extend(['--calibration',c['calibrations'][j['task']]])
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1');env.pop('CUDA_VISIBLE_DEVICES',None)
    with log.open('w') as f:p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    j.update(state='running',gpu=gpu,pid=p.pid,start_ticks=stat(p.pid)[19],output=str(d),log=str(log),command=cmd,started_at=time.time())
    for k in ('last_progress','progress_value','steps','termination_at'):j.pop(k,None)
    print('START',j['id'],gpu,p.pid,flush=True)

def report(out,c,jobs,status):
    lines=['# ManiFeel机制研究运行报告','',f"更新时间：{status['updated_utc']}；状态：{status['state']}。完成{status['completed_jobs']}/{len(jobs)}项：捕获{status['capture_complete']}/9，重放{status['replay_complete']}/9，区域干预{status['gated_complete']}/12。",'',
           '捕获90条既有seed复评（不算新独立评测）；区域干预120条。重放固定同一观测、完整10环境batch及噪声13/29。近目标指keypoint距离≤成功阈值+5mm；门控排除已成功轨迹。','',
           '| 螺母装配策略 | 已完成条数 | 成功数 | 触发episode | 干预决策 / 成功前决策 |','| --- | --- | --- | --- | --- |']
    for mode in ['full']+c['modes']:
        selected=[j for j in jobs if j['task']=='nut_bolt_assembly' and j['mode']==mode and j['kind']!='replay' and j['state']=='completed']
        rr=[j['result'] for j in selected]
        lines.append(f"| {mode} | {len(rr)*10}/30 | {sum(r['successes'] for r in rr) if rr else '—'} | {sum(r['triggered_episodes'] for r in rr)} | {sum(r['active_decisions'] for r in rr)} / {sum(r['eligible_decisions'] for r in rr)} |")
    lines+=['','当前作业：']+[f"- GPU{j.get('gpu')}：{j['id']}，{j.get('steps',0)}。" for j in jobs if j['state']=='running']
    errors=[j for j in jobs if j['state'] in ('failed','blocked')]
    if errors:lines+=['','异常：']+[f"- {j['id']}：{j.get('error')}" for j in errors]
    lines+=['',f'[几何分析]({out}/geometry/REPORT.md) · [重放机制汇总]({out}/replay_summary/REPORT.md) · [任务状态]({out}/jobs.json) · [协议]({out}/protocol.json)。',
            '', '同状态动作变化是模型敏感度，不等同真实物体运动；区域干预不是接触干预。不同策略进入区域的概率会变化，不能把近/远区效果相加成贡献率。']
    text='\n'.join(lines)+'\n';(out/'REPORT.md').write_text(text)
    target=(Path(__file__).resolve().parents[4] / 'docs/archive/reports/analysis.md');start='<!-- L1_MECHANISMS_LIVE_START -->';end='<!-- L1_MECHANISMS_LIVE_END -->'
    old=target.read_text()
    if start in old:
        before,tail=old.split(start,1);_,after=tail.split(end,1);new=before+start+'\n'+text+end+after
    else:new=old.rstrip()+'\n\n'+start+'\n'+text+end+'\n'
    tmp=target.with_suffix('.mechanisms.tmp');tmp.write_text(new);tmp.replace(target)
    py='/public/home/wangzihao/.local/miniforge3/envs/manifeel/bin/python'
    # Recompute completed replay groups, preserving source per-state arrays.
    summarizer=Path(c['source'])/'scripts/manifeel/summarize_l1_counterfactual.py'
    if summarizer.exists() and status['replay_complete']:
        with (out/'summarize.log').open('a') as stream:
            subprocess.run([py,str(summarizer),'--root',str(out)],stdout=stream,stderr=subprocess.STDOUT,timeout=180,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);out=p.parse_args().root
    c=json.loads((out/'protocol.json').read_text());lock=(out/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=json.loads((out/'jobs.json').read_text()) if (out/'jobs.json').exists() else build(out,c);lookup={j['id']:j for j in jobs};fingerprint=None
    while True:
        for j in jobs:
            if j['state']!='running':continue
            if not alive(j):
                try:r=check(j,c)
                except Exception as e:j.update(state='failed',error=f'audit {e!r}');continue
                if r is not None:j.update(state='completed',result=r,finished_at=time.time());print('COMPLETE',j['id'],r,flush=True)
                else:
                    log=Path(j['log']).read_text(errors='replace');fatal=any(s in log for s in ['AssertionError','Trace hooks changed','Initial simulator state differs','Initial per-environment sensor observations differ'])
                    j.setdefault('history',[]).append({k:j.get(k) for k in ['output','log','pid','attempt']})
                    j.update(state='failed' if fatal or j['attempt'] else 'pending',error='Incomplete; see retained log',attempt=j['attempt']+1)
                continue
            progress=Path(j['output'])/('status.json' if j['kind']=='replay' else 'progress.json')
            if progress.exists():
                try:
                    heartbeat=json.loads(progress.read_text());v=heartbeat.get('completed_captures',heartbeat.get('steps',0))
                    if v!=j.get('progress_value'):j.update(progress_value=v,steps=v,last_progress=time.time())
                except json.JSONDecodeError:pass
            idle=time.time()-j.get('last_progress',j['started_at']);elapsed=time.time()-j['started_at']
            if idle>1200 or elapsed>5400 or j.get('termination_at'):
                cmd=Path(f"/proc/{j['pid']}/cmdline").read_bytes();assert str(out).encode() in cmd and os.getpgid(j['pid'])==j['pid']
                if 'termination_at' not in j:j['termination_at']=time.time();os.killpg(j['pid'],signal.SIGTERM)
                elif time.time()-j['termination_at']>20:os.killpg(j['pid'],signal.SIGKILL)
        for j in jobs:
            if j['state']=='pending' and (jobs[0]['state']=='failed' or (j['kind']!='capture' and lookup[f"capture_{j['task']}_{j['seed']}"]['state'] in ('failed','blocked'))):j.update(state='blocked',error='Required capture failed')
        if jobs[0]['state']=='completed':
            busy={j['gpu'] for j in jobs if j['state']=='running'}
            rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            def eligible(j):
                if j['state']!='pending':return False
                if j['kind']=='capture':return True
                if lookup[f"capture_{j['task']}_{j['seed']}"]['state']!='completed':return False
                return j['kind']!='replay' or (out/'REPLAY_READY.json').exists()
            for line in rows.splitlines():
                gpu,used,util=map(int,line.split(','))
                if gpu not in c['allowed_gpus'] or gpu in busy or used>500 or util>5 or len(busy)>=3:continue
                pending=[j for j in jobs if eligible(j)]
                # First matched-noise replay before remaining captures; then captures, remaining replay, gates.
                pending.sort(key=lambda j: (-2 if j['id']=='replay_nut_bolt_assembly_910101' else -1 if j['id']=='utility_mean_near_nut_bolt_assembly_910101' and lookup['replay_nut_bolt_assembly_910101']['state']=='completed' else {'capture':0,'replay':1,'gated':2}[j['kind']]))
                if pending:launch(pending[0],gpu,out,c,lookup);busy.add(gpu)
        atomic(out/'jobs.json',jobs)
        finished=all(j['state'] in ('completed','failed','blocked') for j in jobs)
        status=dict(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),state=('complete' if all(j['state']=='completed' for j in jobs) else 'finished_with_errors') if finished else 'running',completed_jobs=sum(j['state']=='completed' for j in jobs),total_jobs=len(jobs),active=[dict(id=j['id'],gpu=j['gpu'],pid=j['pid'],progress=j.get('steps',0)) for j in jobs if j['state']=='running'],failed=[j['id'] for j in jobs if j['state'] in ('failed','blocked')])
        for kind in ['capture','replay','gated']:status[kind+'_complete']=sum(j['kind']==kind and j['state']=='completed' for j in jobs)
        atomic(out/'status.json',status);fp=[(j['id'],j['state']) for j in jobs]
        if fp!=fingerprint:
            fingerprint=fp
            try:report(out,c,jobs,status)
            except Exception:traceback.print_exc()
        while True:
            try:
                if os.waitpid(-1,os.WNOHANG)[0]==0:break
            except ChildProcessError:break
        if finished:atomic(out/'COMPLETE.json',status);return
        time.sleep(15)
if __name__=='__main__':main()
