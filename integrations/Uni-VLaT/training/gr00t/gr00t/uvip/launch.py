"""Train a native Teacher, label its data, then train its matched UVIP Student.

Run stages in separate processes. Teacher/student use torchrun for multi-GPU;
label generation uses one GPU. Native checkpoints remain independently usable.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.experiment.experiment import run
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
from gr00t.model.registry import MODEL_REGISTRY
from .config import atomic_json, digest, native_config, read_recipe,require_gpu_gate
from .labels import LabelBank, generate_labels, make_contract
from .model import install_uvip


def install_stop_callback():
    """Save optimizer/scheduler/RNG at a step boundary before a Slurm requeue."""
    from transformers import TrainerCallback
    from gr00t.experiment import experiment
    from gr00t.experiment.trainer import Gr00tTrainer

    class StopCallback(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            stop=os.environ.get('UVIP_STOP_FILE')
            if stop and Path(stop).exists():
                control.should_save=True
                control.should_training_stop=True
            return control

    class GracefulTrainer(Gr00tTrainer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.add_callback(StopCallback())

    experiment.Gr00tTrainer=GracefulTrainer


def load_teacher(path, backbone):
    model, info = Gr00tN1d7.from_pretrained(path, model_name=backbone,
        local_files_only=True, transformers_loading_kwargs={'local_files_only':True},
        output_loading_info=True)
    errors={k:info[k] for k in ('missing_keys','unexpected_keys','mismatched_keys') if info.get(k)}
    if errors or model.config.uvip_enabled:
        raise ValueError(f'Teacher must strictly match a native checkpoint: {errors}')
    return model.eval().requires_grad_(False)


def final_teacher(root,config):
    path=Path(root)/'teacher'/f'checkpoint-{config.training.max_steps}'
    state=json.loads((path/'trainer_state.json').read_text())
    if state['global_step']!=config.training.max_steps:
        raise ValueError('Teacher has not reached the declared training budget')
    return path


def restored_teacher_config(path,backbone):
    config=Gr00tN1d7Config.from_pretrained(path,local_files_only=True)
    config.model_name=str(Path(backbone).resolve())
    # Modern saved processor settings override legacy dataclass defaults.
    if config.shortest_image_edge is not None or config.crop_fraction is not None:
        config.image_crop_size=None
        config.image_target_size=None
    return config


def training_already_complete(config, *, smoke=False):
    """A requeued job must not advance a finished stage by one extra update."""
    from transformers.trainer_utils import get_last_checkpoint
    last=get_last_checkpoint(config.training.output_dir) if Path(config.training.output_dir).exists() else None
    if last is None:
        return False
    step=json.loads((Path(last)/'trainer_state.json').read_text())['global_step']
    if step>config.training.max_steps and not (smoke and step==3 and config.training.max_steps==2):
        raise ValueError('Existing checkpoint exceeds the declared training budget')
    if step>=config.training.max_steps:
        print(f'Stage already complete at {last}; no extra optimizer step',flush=True)
        return True
    return False


def finish_stage(config,root,stage,smoke,rank):
    if rank!=0 or smoke:
        return
    stop=os.environ.get('UVIP_STOP_FILE')
    if stop and Path(stop).exists():
        return
    from .verify import verify_training
    report=verify_training(Path(root)/stage,config.training.max_steps,config.training.save_steps,stage=='student',
                           require_eval=config.training.eval_strategy!='no')
    archive_root=Path(os.environ.get('UVIP_ARCHIVE_ROOT','/data/wangzihao/archives/univlat_uvip/g1_three_tasks_v1'))
    archive=archive_root/Path(root).name/stage/Path(report['checkpoint']).name
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        temporary=archive.with_name(archive.name+'.copying')
        shutil.copytree(report['checkpoint'],temporary,dirs_exist_ok=True)
        temporary.replace(archive)
    report['external_archive']=str(archive)
    atomic_json(Path(root)/f'{stage}_complete.json',report)


class MatchedPipeline(Gr00tN1d7Pipeline):
    """Use identical deterministic observations for Teacher, labels and Student."""

    def _create_dataset(self,save_cfg_dir):
        if getattr(self.config,'uvip_external_teacher',None):
            from .pretrained import pretrained_dataset
            datasets=pretrained_dataset(self,save_cfg_dir)
        else:
            datasets=super()._create_dataset(save_cfg_dir)
        self.processor.eval()
        return datasets


class UVIPPipeline(MatchedPipeline):
    # Set once by this executable before registration; no global state in model inference.
    settings=None

    def _create_model(self):
        model=load_teacher(self.config.training.start_from_checkpoint,self.config.model.model_name)
        for name in ('lora_rank','utility_weight','context_dim'):
            setattr(model.config,'uvip_'+name,self.settings['uvip'][name])
        install_uvip(model)
        bank=LabelBank(self.settings['labels'],allow_smoke=self.settings['smoke'])
        model.uvip.utility_rms.copy_(bank.rms.to(model.uvip.utility_rms))
        (self.save_cfg_dir/'final_model_config.json').write_text(model.config.to_json_string())
        atomic_json(self.save_cfg_dir/'uvip_identity.json',{
            'label_contract_id':bank.contract_id,'recipe':self.settings['recipe'],
            'trainable_parameters':[name for name,p in model.named_parameters() if p.requires_grad]})
        return model

    def _create_dataset(self,save_cfg_dir):
        train,validation=super()._create_dataset(save_cfg_dir)
        if len(train.datasets)!=1:
            raise ValueError('The six G1 recipes are independent single-task runs')
        dataset=train.datasets[0]
        self.processor.save_pretrained(save_cfg_dir/'label_processor')
        expected=make_contract(self.config.training.start_from_checkpoint,dataset,
            save_cfg_dir/'label_processor',self.settings['uvip'],smoke=self.settings['smoke'])
        from .labels import identity
        bank=LabelBank(self.settings['labels'],expected_id=identity(expected),allow_smoke=self.settings['smoke'])
        dataset.uvip_labels=bank
        if self.settings['smoke']:
            # Bound smoke sampling to the explicitly labelled windows; formal
            # runs retain the full native sampler without dropping any windows.
            by_episode={}
            for episode,frame in bank.values:
                by_episode.setdefault(episode,[]).append(frame)
            dataset.sharded_episodes=[[(ep,np.array(sorted(frames))) for ep,frames in sorted(by_episode.items())]]
            dataset.shard_lengths=np.array([len(bank.values)])
            train.shard_sampling_schedule=train.generate_shard_sampling_schedule()
        return train,validation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','teacher','labels','student'],required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--base-model',type=Path,required=True)
    parser.add_argument('--backbone',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume-smoke',action='store_true')
    parser.add_argument('--smoke-gpus',type=int,default=1)
    args=parser.parse_args()
    if args.resume_smoke and (not args.smoke or args.stage!='student'):
        parser.error('--resume-smoke requires --smoke --stage student')
    os.environ['GR00T_BACKBONE_NAME']=str(args.backbone.resolve())
    recipe=read_recipe(args.config)
    external='teacher_checkpoint' in recipe
    if external and args.stage=='teacher':
        raise ValueError('Archived-Teacher recipes start at labels; do not retrain Teacher')
    root=args.output_root/recipe['name']
    if args.smoke: root=root/'smoke'
    root.mkdir(parents=True,exist_ok=True)
    # Rank zero prepares shared files before other ranks read them.
    rank=int(os.environ.get('RANK','0'))
    if int(os.environ.get('WORLD_SIZE','1'))>1:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        torch.distributed.init_process_group('nccl')
    if rank==0:
        if external:
            from .pretrained import pretrained_config
            config=pretrained_config(recipe,root,args.dataset_root,args.backbone,smoke=args.smoke)
        else:
            config=native_config(recipe,root,args.dataset_root,args.base_model,smoke=args.smoke)
        if args.smoke:
            config.training.num_gpus=args.smoke_gpus
            config.training.global_batch_size=args.smoke_gpus
            config.data.num_shards_per_epoch=max(1,2*args.smoke_gpus)
        atomic_json(root/'recipe.json',recipe)
        config.save(root/'resolved_baseline.yaml')
    if torch.distributed.is_initialized(): torch.distributed.barrier()
    if rank!=0:
        from gr00t.configs.base_config import Config
        config=Config().load(root/'resolved_baseline.yaml')
    config.validate()
    if args.stage=='prepare':
        print(json.dumps({'prepared':str(root),'max_steps':config.training.max_steps,
              'global_batch_size':config.training.global_batch_size,'save_steps':config.training.save_steps}),flush=True)
        return
    if not args.smoke:
        if recipe.get('baseline_suite')=='native_taconly_v1':
            gate_root=os.environ.get('UVIP_GATE_ROOT')
            if not gate_root: raise ValueError('Set UVIP_GATE_ROOT to the native/taconly validation root')
            if args.stage=='teacher':
                from .config import require_cpu_baseline_gate
                require_cpu_baseline_gate(gate_root,recipe)
            else:
                require_gpu_gate(gate_root,('gr00t_native','gr00t_taconly'))
        elif external:
            from .pretrained import require_pretrained_gate
            gate_root=os.environ.get('UVIP_GATE_ROOT')
            if not gate_root: raise ValueError('Set UVIP_GATE_ROOT to the archived-Teacher GPU smoke root')
            require_pretrained_gate(gate_root,recipe)
        elif args.stage=='student':
            gate_root=os.environ.get('UVIP_GATE_ROOT')
            if not gate_root: raise ValueError('Set UVIP_GATE_ROOT to the completed same-source GPU smoke root')
            require_gpu_gate(gate_root)
        else:
            native_gate=os.environ.get('UVIP_NATIVE_GATE_ROOT')
            if not native_gate: raise ValueError('Set UVIP_NATIVE_GATE_ROOT to the completed native GPU smoke')
            for route in ('gr00t_native','univlat_ours'):
                report=json.loads((Path(native_gate)/f'{route}_verification.json').read_text())
                if not report.get('complete') or report.get('uvip') is not False:
                    raise ValueError('Native GPU training/save/resume validation has not passed')
    if not torch.cuda.is_available(): raise RuntimeError('Training and labelling require a GPU allocation')
    if args.stage in ('teacher','student') and int(os.environ.get('WORLD_SIZE','1'))!=config.training.num_gpus:
        raise RuntimeError('Launch process count must equal the configured GPU count; use torchrun')
    install_stop_callback()
    if args.stage=='teacher':
        MODEL_REGISTRY[Gr00tN1d7Config]=MatchedPipeline
        if not training_already_complete(config,smoke=args.smoke):
            run(config)
        finish_stage(config,root,'teacher',args.smoke,rank)
        return
    if external:
        from .pretrained import teacher_path as archived_teacher_path
        teacher_path=archived_teacher_path(recipe)
    else:
        teacher_path=final_teacher(root,config)
    config.model=restored_teacher_config(teacher_path,args.backbone)
    config.training.start_from_checkpoint=str(teacher_path)
    if bool(config.model.use_tactile)!=(recipe['route'] in ('univlat_ours','gr00t_taconly')):
        raise ValueError('Teacher route does not match recipe')
    if recipe['route']=='gr00t_taconly' and any(getattr(config.model,key) for key in
            ('use_tactile_dream','dream_state','dream_vision','use_tactile_temporal')):
        raise ValueError('A taconly Teacher cannot contain dreaming or temporal modules')
    if args.stage=='labels':
        if int(os.environ.get('WORLD_SIZE','1'))!=1:
            raise ValueError('Labels use a single GPU process; launch without torchrun')
        directory=root/'label_setup';directory.mkdir(exist_ok=True)
        pipeline=MatchedPipeline(config,directory)
        train,_=pipeline._create_dataset(directory)
        if len(train.datasets)!=1: raise ValueError('Expected one task')
        pipeline.processor.save_pretrained(directory/'processor')
        contract=make_contract(teacher_path,train.datasets[0],directory/'processor',recipe['uvip'],smoke=args.smoke)
        teacher=load_teacher(teacher_path,str(args.backbone.resolve())).cuda()
        generate_labels(teacher,train.datasets[0],pipeline._create_collator(),root/'labels',contract,
                        max_windows=8 if args.smoke else None)
        return
    config.training.output_dir=str(root/'student')
    if args.resume_smoke: config.training.max_steps=3
    for name in ('lora_rank','utility_weight','context_dim'):
        setattr(config.model,'uvip_'+name,recipe['uvip'][name])
    config.model.uvip_enabled=True
    UVIPPipeline.settings={'uvip':recipe['uvip'],'labels':str(root/'labels'),
                           'smoke':args.smoke,'recipe':recipe}
    MODEL_REGISTRY[Gr00tN1d7Config]=UVIPPipeline
    if not training_already_complete(config,smoke=args.smoke):
        run(config)
    finish_stage(config,root,'student',args.smoke,rank)


if __name__=='__main__': main()
