"""Distributed RDT training with strict pretrained loading.

Run --smoke to validate the model, configuration, and source before training.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler

from .data import RDTFeatureDataset
from .rdt import RDTOurs
from .notac import is_notac, validate_method, audit_notac

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def source_manifest():
    root=Path(__file__).parent
    # Validate the source dependencies used by this backbone.
    files=[root/n for n in ('train_rdt.py','rdt.py','ours.py','notac.py','data.py','cache_rdt.py')]
    files+=[root/'no_hands.py']+list((root/'vendor').rglob('*.py'))
    return {str(p.relative_to(root)):digest(p) for p in sorted(files)}

def main():
    p=argparse.ArgumentParser()
    for name in ['dataset','assets','models','features','output','rdt_repo']: p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    p.add_argument('--smoke',action='store_true'); p.add_argument('--micro-batch',type=int,default=2)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE']); local=int(os.environ['LOCAL_RANK'])
    assert world in (4,8),'Only validated single-node 4/8-GPU layouts are supported'
    torch.cuda.set_device(local); device=torch.device('cuda',local)
    dist.init_process_group('nccl')
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    config=json.loads((a.assets/'training_contract.json').read_text())
    assert a.dataset.name==config['dataset'],'Wrong task dataset path'
    assert json.loads((a.dataset/'meta/tasks.jsonl').read_text())=={'task_index':0,'task':config['prompt']}
    validate_method(config)
    assert config['physical_hands_installed'] is False and config['action_dim']==78
    assert config['global_batch_size']%(world*a.micro_batch)==0
    accumulated=config['global_batch_size']//(world*a.micro_batch)
    gate=a.assets/'rdt_distributed_smoke_PASS.json'
    source=source_manifest(); contract_hash=digest(a.assets/'training_contract.json')
    dataset_gate=json.loads((a.assets/'REMOTE_DATASET_VERIFIED.json').read_text())
    assert dataset_gate['manifest_sha256']==digest(a.assets/'dataset_manifest.json')
    if not a.smoke:
        verified=json.loads(gate.read_text())
        assert verified['source']==source and verified['contract_sha256']==contract_hash
        assert verified['world_size']==world,'Smoke must use the same GPU count as training'
        assert verified['micro_batch']==a.micro_batch
    official=a.models/'rdt-1b'
    verified_assets=json.loads((official/'VERIFIED_ASSETS.json').read_text())
    assert verified_assets['revision']=='eb09036cc64ca4945051acbd1bd581d30a1d7711'
    # All ranks load the exact same source; fail rather than hide missing keys.
    import sys
    sys.path.insert(0,str(a.rdt_repo))
    from models.rdt_runner import RDTRunner
    native=json.loads((official/'config.json').read_text())
    runner=RDTRunner(
        config=native, dtype=torch.float32,
        **{k:native[k] for k in ('action_dim','pred_horizon','lang_token_dim','img_token_dim',
                                'state_token_dim','max_lang_cond_len','img_cond_len',
                                'lang_pos_embed_config','img_pos_embed_config')})
    weights=torch.load(official/'pytorch_model.bin',map_location='cpu',weights_only=True)
    runner.load_state_dict(weights,strict=True)
    del weights
    model=RDTOurs(runner,config).to(device)
    # RDT has frozen external language/vision towers; every trainable token path
    # and OURS head lives inside this DDP module. Legacy native state positional
    # parameter tails can receive zero gradients, but no weights are silently lost.
    ddp=DDP(model,device_ids=[local],find_unused_parameters=True)
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=5e-5,betas=(.9,.999),weight_decay=.01)
    training=RDTFeatureDataset(a.dataset,a.assets,a.features,'train')
    sampler=DistributedSampler(training,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=True)
    loader=DataLoader(training,batch_size=a.micro_batch,sampler=sampler,num_workers=a.workers,
                      pin_memory=True,drop_last=True,persistent_workers=a.workers>0)
    validation=RDTFeatureDataset(a.dataset,a.assets,a.features,'val')
    val_loader=DataLoader(validation,batch_size=a.micro_batch,
                         sampler=DistributedSampler(validation,num_replicas=world,rank=rank,shuffle=False),num_workers=0)
    effective={**config,'backbone':'RDT-1B','pretrained_revision':verified_assets['revision'],
               'trainable':'native RDT trunk/adaptors + '+('state adaptor (NoTac)' if is_notac(config) else 'OURS')+'; external SigLIP/T5 frozen',
               'native_action_carrier':128,'supervised_action_dim':78,'physical_motion_dim':64,
               'image_history_frames':1,'camera_views':['ego_view_left','ego_view_right'],
               'image_cache':'frozen SigLIP tokens, no augmentation','optimizer':'AdamW',
               'peak_lr':5e-5,'warmup_steps':1000,'weight_decay':.01,'micro_batch':a.micro_batch,
               'world_size':world,'gradient_accumulation':accumulated,'source':source,
               'training_samples':len(training),'validation_samples':len(validation),
               'contract_sha256':contract_hash,'pretrained_strict_load':True}
    if is_notac(config): effective['notac_audit']=audit_notac(model)
    if rank==0:
        a.output.mkdir(parents=True,exist_ok=True)
        assert not (a.output/'DONE.json').exists(),'Never overwrite a completed run'
        assert not (a.output/'effective_config.json').exists(),'Choose a fresh output for each attempt'
        (a.output/'effective_config.json').write_text(json.dumps(effective,indent=2))
        print('[EFFECTIVE_CONFIG]',json.dumps(effective),flush=True)
        import wandb
        wb=wandb.init(mode='offline',entity=config['wandb_entity'],project=config['wandb_project'],
                      name=a.output.name,dir=str(a.output),config=effective)
    dist.barrier()
    epoch=0; sampler.set_epoch(epoch); iterator=iter(loader)
    def next_batch():
        nonlocal epoch,iterator
        try: b=next(iterator)
        except StopIteration:
            epoch+=1; sampler.set_epoch(epoch); iterator=iter(loader); b=next(iterator)
        return {k:v.to(device,non_blocking=True) for k,v in b.items()}
    steps=2 if a.smoke else config['max_steps']
    start=time.monotonic(); baseline=model.runner.model.final_layer.ffn_final.fc2.weight.detach().clone() if a.smoke else None
    def save(step):
        dist.barrier()
        if rank==0:
            dest=a.output/f'checkpoint-{step}'
            dest.mkdir(exist_ok=False)
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,
                        'config':effective},dest/'training.pt')
            (dest/'config.json').write_text(json.dumps(effective,indent=2))
            (dest/'norm_stats.json').write_bytes((a.assets/'norm_stats.json').read_bytes())
            (dest/'COMPLETE.json').write_text(json.dumps({'step':step,'sha256':digest(dest/'training.pt')}))
            if is_notac(config):
                # Retain all model weights and the two latest optimizer states.
                checkpoints=sorted(a.output.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
                for old in checkpoints[:-2]:
                    marker=old/'COMPLETE.json'; record=json.loads(marker.read_text())
                    if record.get('optimizer_retained') is False: continue
                    payload=torch.load(old/'training.pt',map_location='cpu',weights_only=False)
                    payload.pop('optimizer',None)
                    temporary=old/'model_only.tmp'
                    torch.save(payload,temporary); del payload
                    temporary.replace(old/'training.pt')
                    record.update(sha256=digest(old/'training.pt'),optimizer_retained=False)
                    marker.write_text(json.dumps(record))
                    print('[COMPACTED_OWN_NOTAC_OPTIMIZER]',str(old),flush=True)
        dist.barrier()
    for step in range(1,steps+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr']=5e-5*min(1.,step/1000.)
        sums=torch.zeros(5,device=device)
        for micro in range(accumulated):
            batch=next_batch()
            with ddp.no_sync() if micro<accumulated-1 else nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16): total,parts=ddp(**batch)
                assert torch.isfinite(total),'nonfinite training loss'
                (total/accumulated).backward()
            sums+=torch.stack([total.detach(),*[parts[k].detach() for k in ('action','tactile','state','vision')]])/accumulated
        grad=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
        optimizer.step()
        if not is_notac(config): model.ours.update_teachers()
        dist.all_reduce(sums); sums/=world
        if rank==0 and (step<=2 or step%10==0):
            values=dict(zip(('loss','action_loss','tactile_loss','state_loss','vision_loss'),sums.cpu().tolist()))
            values.update(step=step,epoch=epoch,grad_norm=float(grad),steps_per_second=step/(time.monotonic()-start))
            with (a.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(values)+'\n')
            print('[TRAIN]',json.dumps(values),flush=True); wb.log(values,step=step)
        if not a.smoke and step%1000==0:
            model.eval(); losses=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for j,b in enumerate(val_loader):
                    if j==8: break
                    b={k:v.to(device) for k,v in b.items()}; value,parts=model(**b)
                    losses.append(torch.stack((value,parts['action'])))
            mean=torch.stack(losses).mean(0); dist.all_reduce(mean); mean/=world
            if rank==0:
                wb.log({'val/loss':float(mean[0]),'val/action_loss':float(mean[1])},step=step)
                print('[VAL]',step,mean.tolist(),flush=True)
        if step==steps or step%config['save_interval']==0: save(step)
    if a.smoke:
        assert not torch.equal(baseline,model.runner.model.final_layer.ffn_final.fc2.weight),'no parameter update'
        # Restore the actual saved full-size model and exercise deployed sampling.
        loaded=torch.load(a.output/f'checkpoint-{steps}'/'training.pt',map_location=device,weights_only=False)
        model.load_state_dict(loaded['model'],strict=True); del loaded
        model.eval(); b=next_batch()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            inputs={k:b[k][:1] for k in ['language','language_mask','image_features','state_current']}
            if not is_notac(config): inputs['tactile_history']=b['tactile_history'][:1]
            action=model.sample_actions(**inputs)
        assert action.shape==(1,40,78) and torch.isfinite(action).all() and torch.all(action[:,:,64:]==0)
        if rank==0:
            gate.write_text(json.dumps({'source':source,'contract_sha256':contract_hash,'world_size':world,
                                        'micro_batch':a.micro_batch,
                                        'strict_load':True,'real_batch_backward':True,'checkpoint_reload':True,
                                        'finite_inference':True,'smoke_output':str(a.output)},indent=2))
    if rank==0:
        (a.output/'DONE.json').write_text(json.dumps({'step':steps,'smoke':a.smoke}))
        wb.finish(); print('[SMOKE_PASS]' if a.smoke else '[TRAINING_COMPLETED]',steps,flush=True)
    dist.barrier(); dist.destroy_process_group()

if __name__=='__main__': main()
