#!/usr/bin/env python3
"""Check the unchanged action prefix before a near-region intervention triggers."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root
jobs=json.loads((root/'jobs.json').read_text());lookup={j['id']:j for j in jobs};rows=[]
for j in jobs:
    if j['state']!='completed' or j['kind']!='gated' or not j['mode'].endswith('_near'):continue
    ref=lookup[f"capture_{j['task']}_{j['seed']}"]
    with np.load(Path(j['output'])/'decision_geometry.npz') as d:mask=d['active'].copy()
    with np.load(Path(j['output'])/'rollouts.npz') as d:actions=d['actions'].copy();kp=d['task_keypoints_plug'].copy()
    with np.load(Path(ref['output'])/'rollouts.npz') as d:base=d['actions'].copy();bk=d['task_keypoints_plug'].copy()
    for e in range(len(actions)):
        indices=np.flatnonzero(mask[:,e]);stop=int(indices[0]*8) if len(indices) else len(actions[e])
        row=dict(job=j['id'],environment=e,first_trigger_step=int(stop) if len(indices) else None,prefix_steps=stop,candidate_gpu=j['gpu'],reference_gpu=ref['gpu'])
        if stop:
            row.update(action_bitwise_equal=bool(np.array_equal(actions[e,:stop],base[e,:stop])),action_max_abs_error=float(np.abs(actions[e,:stop]-base[e,:stop]).max()),keypoints_max_abs_error_m=float(np.abs(kp[e,:stop]-bk[e,:stop]).max()))
        rows.append(row)
result=dict(note='Near-only should preserve full policy before its first trigger. CrossGPU/simulation numerical differences are reported, never silently treated as exact. Empty prefixes carry no equivalence evidence.',episodes=rows)
(root/'region_prefix_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(episodes=len(rows),nonempty=sum(r['prefix_steps']>0 for r in rows),action_prefix_exact=sum(r.get('action_bitwise_equal',False) for r in rows))))
