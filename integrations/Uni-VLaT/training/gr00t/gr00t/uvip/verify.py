"""Validate saved native/UVIP training and independent portable inference."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from .config import atomic_json,runtime_fingerprint


def selected_tensors(folder,fragment):
    result={}
    for path in Path(folder).glob('*.safetensors'):
        with safe_open(path,framework='pt',device='cpu') as handle:
            for key in handle.keys():
                if fragment in key: result[key]=handle.get_tensor(key)
    return result


def verify_training(root,steps,save_steps,uvip,*,require_eval=True):
    root=Path(root);checkpoint=root/f'checkpoint-{steps}'
    state=json.loads((checkpoint/'trainer_state.json').read_text())
    if state['global_step']!=steps: raise ValueError('Wrong final step')
    for name in ('optimizer.pt','scheduler.pt','config.json','statistics.json','processor_config.json'):
        if not (checkpoint/name).is_file(): raise ValueError('Missing checkpoint state '+name)
    if not list(checkpoint.glob('rng_state*.pth')): raise ValueError('Missing RNG state')
    for step in [0,*range(save_steps,steps+1,save_steps)]:
        if not (root/f'checkpoint-{step}').is_dir(): raise ValueError('Periodic checkpoint was pruned')
    keys=('loss','grad_norm') + (('eval_action_mse',) if require_eval else ())
    metrics={key:[row[key] for row in state['log_history'] if key in row] for key in keys}
    for key,values in metrics.items():
        if not values or not all(math.isfinite(v) for v in values): raise ValueError('Missing/nonfinite '+key)
    if not any(v>0 for v in metrics['grad_norm']): raise ValueError('No nonzero gradients')
    config=json.loads((checkpoint/'config.json').read_text())
    if bool(config.get('uvip_enabled',False))!=uvip: raise ValueError('Wrong model route')
    fragment='.up.weight' if uvip else 'action_head.action_decoder'
    initial=selected_tensors(root/'checkpoint-0',fragment)
    final=selected_tensors(checkpoint,fragment)
    changed=[name for name,value in initial.items() if name in final and not torch.equal(value,final[name])]
    if not changed: raise ValueError('No expected action parameter updates')
    return {'checkpoint':str(checkpoint),'steps':steps,'metrics':metrics,'updated_parameters':changed}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--backbone',required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if not args.smoke: parser.error('This executable currently verifies bounded smoke runs')
    teacher=verify_training(args.root/'teacher',2,1,False)
    student=verify_training(args.root/'student',3,1,True)
    # Load all checkpoint-owned modules/normalizers independently of the Teacher.
    model,info=Gr00tN1d7.from_pretrained(student['checkpoint'],model_name=args.backbone,
        local_files_only=True,transformers_loading_kwargs={'local_files_only':True},output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys')):
        raise ValueError('Portable UVIP restore is not strict')
    from gr00t.configs.base_config import Config
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    config=Config().load(args.root/'resolved_baseline.yaml')
    rng_files=list((args.root/'student/checkpoint-3').glob('rng_state*.pth'))
    if len(rng_files)!=config.training.num_gpus:
        raise ValueError('Missing per-rank RNG checkpoint states')
    config.model=model.config
    config.training.start_from_checkpoint=student['checkpoint']
    folder=args.root/'portable_check';folder.mkdir(exist_ok=True)
    pipeline=Gr00tN1d7Pipeline(config,folder)
    _,val=pipeline._create_dataset(folder)
    pipeline.processor.eval()
    batch=pipeline._create_collator()([val[0]])['inputs']
    for key in ('action','action_mask','future_pixel_values','future_image_grid_thw','uvip_target'):
        batch.pop(key,None)
    batch['state']=batch['state'][:,:config.model.state_history_length]
    if 'tactile' in batch:
        batch['tactile']=batch['tactile'][:,:model.action_head.tactile_history_length]
    model.cuda().eval().requires_grad_(False)
    with torch.no_grad(): output=model.get_action(batch)
    action=output['action_pred']
    if action.shape!=(1,40,132) or not torch.isfinite(action).all():
        raise ValueError('Invalid portable action output')
    atomic_json(args.root/'SMOKE_PASS.json',{'teacher':teacher,'student':student,
        'portable_inference':True,'utility_shape':list(output['uvip_utility'].shape),
        'resume_checkpoint':2,'complete':True,'world_size':config.training.num_gpus,
        'source_fingerprint':runtime_fingerprint()})
    print('UVIP_SMOKE_PASS',str(args.root),flush=True)


if __name__=='__main__': main()
