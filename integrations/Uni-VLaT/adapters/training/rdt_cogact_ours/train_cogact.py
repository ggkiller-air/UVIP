"""FSDP CogACT training with pretrained-model validation."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from torch.distributed.fsdp import StateDictType, FullStateDictConfig, LocalStateDictConfig
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import DataLoader, DistributedSampler
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from timm.models.vision_transformer import Block

from .cogact_policy import CogACTPolicy, upstream_imports
from .cogact import CogACTOursHead
from .cogact_data import CogACTDataset
from .vendor.tactile_encoder import ema_update
from .notac import is_notac, validate_method, audit_notac


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    for k in ('dataset','assets','models','images','repo','openvla_repo','output'):
        p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--smoke',action='store_true'); p.add_argument('--micro-batch',type=int,default=4)
    a=p.parse_args(); rank=int(os.environ['RANK']); local=int(os.environ['LOCAL_RANK']); world=int(os.environ['WORLD_SIZE'])
    assert world in (4, 8), f'Only audited single-node 4/8 GPU layouts are supported: {world}'
    torch.cuda.set_device(local); device=torch.device('cuda',local); dist.init_process_group('nccl')
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    c=json.loads((a.assets/'training_contract.json').read_text())
    validate_method(c)
    assert a.dataset.name==c['dataset']
    assert json.loads((a.dataset/'meta/tasks.jsonl').read_text())=={'task_index':0,'task':c['prompt']}
    assert c['physical_hands_installed'] is False and c['max_steps']==50000
    assert c['global_batch_size']%(world*a.micro_batch)==0
    accum=c['global_batch_size']//(world*a.micro_batch)
    root=Path(__file__).parent
    files=[root/n for n in ('train_cogact.py','cogact.py','cogact_policy.py','cogact_data.py','cache_cogact.py','ours.py','notac.py','data.py')]
    files+=[root/'no_hands.py']+list((root/'vendor').rglob('*.py'))
    source={str(f.relative_to(root)):sha(f) for f in sorted(files)}
    ch=sha(a.assets/'training_contract.json'); gate=a.assets/'cogact_distributed_smoke_PASS.json'
    assert json.loads((a.assets/'REMOTE_DATASET_VERIFIED.json').read_text())['manifest_sha256']==sha(a.assets/'dataset_manifest.json')
    if not a.smoke:
        g=json.loads(gate.read_text()); assert g['source']==source and g['contract_sha256']==ch
        assert g['micro_batch']==a.micro_batch and g['world_size']==world
    print('[LOAD_PRETRAINED]',rank,flush=True)
    net=CogACTPolicy(a.models,c,a.repo,a.openvla_repo)
    Vision,Projector,_,_=upstream_imports(a.repo,a.openvla_repo)
    # Teacher branches stay replicated and frozen; their students are unsharded
    # only for small EMA updates, never the entire 7B LLM.
    notac_audit=audit_notac(net) if is_notac(c) else None
    ignored=[net.llm.lm_head] if is_notac(c) else [net.teacher_vision,net.head.ours.teacher_tactile,net.head.ours.teacher_state,net.llm.lm_head]
    for module in ignored: module.to(device)
    model=FSDP(net,device_id=device,use_orig_params=True,
               auto_wrap_policy=ModuleWrapPolicy({LlamaDecoderLayer,Block,Vision,Projector,CogACTOursHead}),
               ignored_modules=ignored,
               mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,
                                               buffer_dtype=torch.bfloat16,cast_forward_inputs=True),
               limit_all_gathers=True)
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                                lr=2e-5,betas=(.9,.999),weight_decay=.01,foreach=False)
    train=CogACTDataset(a.dataset,a.assets,a.images,'train')
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,seed=42,drop_last=True)
    loader=DataLoader(train,batch_size=a.micro_batch,sampler=sampler,num_workers=2,pin_memory=True,drop_last=True)
    val=CogACTDataset(a.dataset,a.assets,a.images,'val')
    validation=DataLoader(val,batch_size=a.micro_batch,
                         sampler=DistributedSampler(val,num_replicas=world,rank=rank,shuffle=False),num_workers=0)
    effective={**c,'backbone':'CogACT-Base','audit':net.load_audit,'source':source,
               'contract_sha256':ch,'world_size':world,'micro_batch':a.micro_batch,
               'gradient_accumulation':accum,'optimizer':'AdamW','learning_rate':2e-5,
               'warmup_steps':1000,'weight_decay':.01,'parallelism':'FSDP FULL_SHARD',
               'checkpoint_policy':'keep every model; retain optimizer states for latest 2 checkpoints',
               'image_augmentation':False,'vision_teacher':None if is_notac(c) else 'EMA 0.99 of trainable DinoSigLIP',
               'ddim_inference_steps':5,'train_samples':len(train),'val_samples':len(val)}
    if is_notac(c): effective['notac_audit']=notac_audit
    if rank==0:
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/'effective_config.json').write_text(json.dumps(effective,indent=2))
        print('[EFFECTIVE_CONFIG]',json.dumps(effective),flush=True)
        import wandb
        wb=wandb.init(mode='offline',entity=c['wandb_entity'],project=c['wandb_project'],
                      name=a.output.name,dir=str(a.output),config=effective)
    dist.barrier()
    epoch=0; sampler.set_epoch(epoch); iterator=iter(loader)
    def next_batch():
        nonlocal iterator,epoch
        try: b=next(iterator)
        except StopIteration:
            epoch+=1; sampler.set_epoch(epoch); iterator=iter(loader); b=next(iterator)
        return {k:v.to(device,non_blocking=True) for k,v in b.items()}
    def update_teachers():
        if is_notac(c): return
        with FSDP.summon_full_params(net.head,writeback=False): net.head.ours.update_teachers()
        with FSDP.summon_full_params(net.vision,writeback=False):
            # Match names, not iteration order, across nested FSDP wrappers.
            student={k.replace('_fsdp_wrapped_module.',''):v for k,v in net.vision.module.named_parameters()}
            teacher=dict(net.teacher_vision.named_parameters())
            assert set(student)==set(teacher)
            with torch.no_grad():
                for k,target in teacher.items():
                    value=student[k]; assert target.shape==value.shape
                    target.mul_(c['ema_decay']).add_(value.detach(),alpha=1-c['ema_decay'])
                buffers={k.replace('_fsdp_wrapped_module.',''):v for k,v in net.vision.module.named_buffers()}
                for k,value in net.teacher_vision.named_buffers(): value.copy_(buffers[k])
    def save(step):
        dest=a.output/f'checkpoint-{step}'
        if rank==0: dest.mkdir(exist_ok=False)
        dist.barrier()
        # Local optimizer states preserve exact sharding for a same-world resume.
        op=dest/f'optimizer-rank{rank}.pt'
        torch.save(optimizer.state_dict(),op)
        (dest/f'optimizer-rank{rank}.sha256').write_text(sha(op))
        with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
            state=model.state_dict()
        if rank==0:
            torch.save(state,dest/'model.pt')
            (dest/'config.json').write_text(json.dumps(effective,indent=2))
            (dest/'norm_stats.json').write_bytes((a.assets/'norm_stats.json').read_bytes())
            (dest/'COMPLETE.json').write_text(json.dumps(dict(step=step,model_sha256=sha(dest/'model.pt'),
                                                             optimizer_ranks=world,optimizer_retained=True)))
            # Prune this run's optimizer states; retain model weights and configs.
            checkpoints=sorted(a.output.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
            for old in checkpoints[:-2]:
                marker=old/'COMPLETE.json'
                if not marker.is_file(): continue
                record=json.loads(marker.read_text())
                if not record.get('optimizer_retained',False): continue
                for r in range(world):
                    path=old/f'optimizer-rank{r}.pt'
                    if path.is_file(): path.unlink()
                record['optimizer_retained']=False
                marker.write_text(json.dumps(record))
                print('[PRUNED_OWN_OLD_OPTIMIZER_ONLY]',str(old),flush=True)
        del state; dist.barrier()
        return dest
    start=time.monotonic(); steps=2 if a.smoke else c['max_steps']
    # Check a local non-empty shard changes across actual optimizer steps.
    watched=[v for n,v in model.named_parameters() if v.requires_grad and v.numel()>0 and 'final_layer.linear.weight' in n]
    baseline=[v.detach().clone() for v in watched] if a.smoke else []
    for step in range(1,steps+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr']=2e-5*min(1.,step/1000.)
        sums=torch.zeros(5,device=device)
        # Synchronize every microbatch to avoid retaining full-model gradients.
        for _ in range(accum):
            batch=next_batch()
            with torch.autocast('cuda',dtype=torch.bfloat16): total,parts=model(**batch)
            assert torch.isfinite(total)
            (total/accum).backward()
            sums+=torch.stack([total.detach(),*[parts[k].detach() for k in ('action','tactile','state','vision')]])/accum
        grad=model.clip_grad_norm_(1.); assert torch.isfinite(grad)
        optimizer.step(); update_teachers()
        dist.all_reduce(sums); sums/=world
        if rank==0 and (step<=2 or step%10==0):
            values=dict(zip(('loss','action_loss','tactile_loss','state_loss','vision_loss'),sums.cpu().tolist()))
            values.update(step=step,epoch=epoch,grad_norm=float(grad),steps_per_second=step/(time.monotonic()-start))
            with (a.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(values)+'\n')
            print('[TRAIN]',json.dumps(values),flush=True); wb.log(values,step=step)
        if not a.smoke and step%1000==0:
            model.eval(); losses=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for j,b in enumerate(validation):
                    if j==8: break
                    value,parts=model(**{k:v.to(device) for k,v in b.items()})
                    losses.append(torch.stack((value,parts['action'])))
            mean=torch.stack(losses).mean(0); dist.all_reduce(mean); mean/=world
            if rank==0: wb.log({'val/loss':float(mean[0]),'val/action_loss':float(mean[1])},step=step)
        # A later operator request stops only after a complete distributed save.
        # Rank 0 decides, then broadcasts so every FSDP rank enters save together.
        stop_requested=torch.tensor(
            int(not a.smoke and rank==0 and (a.output/'STOP_REQUEST').exists()),
            device=device,dtype=torch.int32)
        dist.broadcast(stop_requested,src=0)
        if step==steps or step%c['save_interval']==0 or stop_requested.item():
            checkpoint=save(step)
        if stop_requested.item():
            if rank==0:
                (a.output/'STOPPED_AFTER_CHECKPOINT.json').write_text(
                    json.dumps(dict(step=step,checkpoint=str(checkpoint))))
                print('[STOPPED_AFTER_COMPLETE_CHECKPOINT]',step,flush=True)
            break
    if a.smoke:
        changed=torch.tensor(float(any(not torch.equal(old,v) for old,v in zip(baseline,watched))),device=device)
        dist.all_reduce(changed,op=dist.ReduceOp.MAX)
        assert changed.item()>0,'no optimizer update'
        state=torch.load(checkpoint/'model.pt',map_location='cpu',mmap=True,weights_only=True)
        with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True,rank0_only=False)):
            model.load_state_dict(state,strict=True)
        del state
        optimizer.load_state_dict(torch.load(checkpoint/f'optimizer-rank{rank}.pt',map_location=device,weights_only=True))
        model.eval(); batch=next_batch()
        inputs={k:batch[k] for k in ('current_dino','current_siglip','state_current')}
        if not is_notac(c): inputs['tactile_history']=batch['tactile_history']
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): action=model(inference=True,**inputs)
        assert action.shape==(a.micro_batch,40,78) and torch.isfinite(action).all() and torch.all(action[:,:,64:]==0)
        if rank==0: gate.write_text(json.dumps(dict(source=source,contract_sha256=ch,
                         micro_batch=a.micro_batch,world_size=world,
                         strict_pretrained=True,backward_and_update=True,checkpoint_reload=True,
                         finite_inference=True,smoke_output=str(a.output)),indent=2))
    if rank==0:
        (a.output/'DONE.json').write_text(json.dumps(dict(step=step,smoke=a.smoke,
                                                        completed_budget=step==steps)))
        wb.finish()
        label='[SMOKE_PASS]' if a.smoke else ('[TRAINING_COMPLETED]' if step==steps else '[TRAINING_STOPPED_EARLY]')
        print(label,step,flush=True)
    dist.barrier(); dist.destroy_process_group()

if __name__=='__main__': main()
