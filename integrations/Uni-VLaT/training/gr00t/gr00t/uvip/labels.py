"""Resumable paired-flow utility labels, indexed by episode/frame identity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
import torch

from .config import atomic_json, digest
from .model import paired_utilities


def identity(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def dataset_identity(path):
    root=Path(path)
    result={}
    for folder in ('meta','data','videos'):
        for file in sorted((root/folder).rglob('*')):
            if file.is_file():
                stat=file.stat()
                result[str(file.relative_to(root))]={'bytes':stat.st_size,
                    'sha256':digest(file) if folder!='videos' else None,
                    'mtime_ns':stat.st_mtime_ns if folder=='videos' else None}
    return result


def draw_samples(config, windows, k, seed, device, dtype):
    """Per-window reproducibility, independent of shard size and label batching."""
    q=(np.arange(k,dtype=np.float64)+.5)/k
    native_time=(1-betaincinv(config.noise_beta_alpha,config.noise_beta_beta,q))*config.noise_s
    noises=[]
    for episode,frame in windows:
        key=int.from_bytes(hashlib.sha256(f'{seed}:{episode}:{frame}'.encode()).digest()[:8],'little')%(2**63-1)
        generator=torch.Generator().manual_seed(key)
        noises.append(torch.randn(k,config.action_horizon,config.max_action_dim,generator=generator))
    return (torch.stack(noises,1).to(device=device,dtype=dtype),
            torch.as_tensor(native_time,device=device,dtype=dtype)[:,None].expand(-1,len(windows)))


def make_contract(teacher_path, dataset, processor_path, settings, *, smoke=False):
    teacher_path=Path(teacher_path)
    weights={p.name:digest(p) for p in sorted(teacher_path.glob('*.safetensors'))}
    if not weights:
        raise ValueError('Teacher has no saved safetensors weights')
    episode_ids=sorted(dataset.episode_indices if dataset.episode_indices is not None
                       else range(len(dataset.episode_loader.episode_lengths)))
    package=Path(__file__).resolve().parents[1]
    source_files=['uvip/model.py','uvip/modules.py','uvip/labels.py','uvip/pretrained.py','uvip/config.py',
                  'model/gr00t_n1d7/gr00t_n1d7.py','model/gr00t_n1d7/processing_gr00t_n1d7.py']
    return {'version':1,'teacher_weights':weights,'teacher_config':digest(teacher_path/'config.json'),
        'source':{name:digest(package/name) for name in source_files},
        'dataset':dataset_identity(dataset.dataset_path),'train_episode_ids':episode_ids,
        'windows':[[eid,dataset.get_effective_episode_length(eid)] for eid in episode_ids],
        'processor':{p.name:digest(p) for p in sorted(Path(processor_path).iterdir()) if p.is_file()},
        'settings':settings,'precision':'fp32_no_tf32','smoke':smoke,
        'estimator':'K stratified Beta inverse-CDF midpoints; paired Gaussian noise; removed minus full',
        'preprocessing':'processor.eval(); no stochastic augmentation or state dropout',
        'normalization':'train-window RMS only; no centering or clipping'}


def generate_labels(teacher, dataset, collator, directory, contract, *, max_windows=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    document={'contract':contract,'id':identity(contract)}
    path=directory/'contract.json'
    if path.exists() and json.loads(path.read_text())!=document:
        raise ValueError('Teacher/data/processor/label settings changed; use a new label directory')
    atomic_json(path,document)
    if (directory/'complete.json').exists():
        return LabelBank(directory, expected_id=document['id'])
    teacher.eval().requires_grad_(False).float()
    dataset.processor.eval()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    settings=contract['settings'];k=settings['draws'];shard_size=settings['label_shard_size']
    total=0;records={};squared=None;all_count=0
    for episode_id,length in contract['windows']:
        episode=None
        for start in range(0,length,shard_size):
            import os
            if os.environ.get('UVIP_STOP_FILE') and Path(os.environ['UVIP_STOP_FILE']).exists():
                return None
            if max_windows is not None and total>=max_windows: break
            stop=min(start+shard_size,length)
            if max_windows is not None: stop=min(stop,start+max_windows-total)
            windows=[(episode_id,i) for i in range(start,stop)]
            file=directory/f'episode-{episode_id:06d}-{start:06d}-{stop:06d}.npz'
            if file.exists():
                with np.load(file,allow_pickle=False) as saved:
                    if str(saved['contract_id'])!=document['id'] or not np.array_equal(saved['windows'],windows):
                        raise ValueError('Stale or mismatched utility shard')
                    utility=saved['utility'].copy()
            else:
                if episode is None: episode=dataset.episode_loader[episode_id]
                utilities=[];variances=[]
                for offset in range(0,len(windows),settings['label_batch_size']):
                    if os.environ.get('UVIP_STOP_FILE') and Path(os.environ['UVIP_STOP_FILE']).exists():
                        return None
                    selected=windows[offset:offset+settings['label_batch_size']]
                    batch=collator([dataset.get_datapoint(episode,frame) for _,frame in selected])['inputs']
                    batch={name:value.to(teacher.device) for name,value in batch.items()}
                    noise,times=draw_samples(teacher.config,selected,k,settings['seed'],teacher.device,torch.float32)
                    utility,var=paired_utilities(teacher,batch,noise,times)
                    utilities.append(utility.cpu().numpy());variances.append(var.cpu().numpy())
                utility=np.concatenate(utilities)
                temporary=file.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.savez(handle,contract_id=document['id'],windows=np.array(windows),utility=utility,
                             variance=np.concatenate(variances))
                temporary.replace(file)
            if len(utility)!=len(windows) or not np.isfinite(utility).all():
                raise ValueError('Incomplete/nonfinite utility shard')
            square=np.square(utility.astype(np.float64)).sum(0)
            squared=square if squared is None else squared+square
            all_count+=len(utility);total+=len(windows);records[file.name]=digest(file)
            print(json.dumps({'event':'utility_labels','windows':total,'episode':episode_id,'frame':stop}),flush=True)
        if max_windows is not None and total>=max_windows: break
    expected=sum(length for _,length in contract['windows'])
    if max_windows is not None: expected=min(expected,max_windows)
    if all_count!=expected or all_count==0:
        raise ValueError('Label generation did not cover its declared training windows')
    rms=np.maximum(np.sqrt(squared/all_count),settings['rms_floor']).astype(np.float32)
    atomic_json(directory/'complete.json',{'contract_id':document['id'],'count':all_count,
        'utility_rms':rms.tolist(),'shards':records,'smoke':contract['smoke']})
    return LabelBank(directory, expected_id=document['id'])


class LabelBank:
    """Validated compact labels shared by native shard/worker sampling."""

    def __init__(self,directory,expected_id=None,allow_smoke=True):
        directory=Path(directory)
        document=json.loads((directory/'contract.json').read_text())
        complete=json.loads((directory/'complete.json').read_text())
        self.contract_id=identity(document['contract'])
        if document['id']!=self.contract_id or complete['contract_id']!=self.contract_id:
            raise ValueError('Label contract checksum mismatch')
        if expected_id is not None and expected_id!=self.contract_id:
            raise ValueError('Unexpected label identity')
        if complete['smoke'] and not allow_smoke:
            raise ValueError('Smoke labels cannot be used in formal training')
        self.rms=torch.tensor(complete['utility_rms'],dtype=torch.float32)
        if not torch.isfinite(self.rms).all() or not (self.rms>0).all():
            raise ValueError('Invalid train-only RMS')
        self.values={}
        for name,sha in complete['shards'].items():
            file=directory/name
            if digest(file)!=sha: raise ValueError('Corrupt utility shard '+name)
            with np.load(file,allow_pickle=False) as saved:
                if str(saved['contract_id'])!=self.contract_id: raise ValueError('Mixed contracts')
                for key,value in zip(saved['windows'],saved['utility']):
                    key=tuple(map(int,key))
                    if key in self.values: raise ValueError('Duplicate utility window')
                    if value.shape!=tuple(self.rms.shape) or not np.isfinite(value).all():
                        raise ValueError('Invalid utility target')
                    self.values[key]=torch.from_numpy(value.copy())
        if len(self.values)!=complete['count']: raise ValueError('Incomplete utility bank')

    def get(self,episode,frame):
        try: return self.values[(episode,frame)]
        except KeyError as exc: raise ValueError(f'Missing utility label for episode={episode}, frame={frame}') from exc
