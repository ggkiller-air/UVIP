"""Identical episode split, normalization, state/action/tactile windows to RDT."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .data import load_episode

class CogACTDataset(Dataset):
    def __init__(self,dataset,assets,images,split='train'):
        dataset,assets,images=map(Path,(dataset,assets,images))
        c=json.loads((assets/'training_contract.json').read_text())
        self.is_notac=c.get('method')=='notac'
        marker=json.loads((images/'READY.json').read_text())
        assert marker['dataset_manifest_sha256']==hashlib.sha256((assets/'dataset_manifest.json').read_bytes()).hexdigest()
        modality=json.loads((dataset/'meta/modality.json').read_text())
        stats=json.loads((assets/'norm_stats.json').read_text())
        self.episodes={}; self.indices=[]
        for eid,path in enumerate(sorted((dataset/'data').rglob('*.parquet'))):
            if (split=='val') != (eid in c['val_episode_ids']): continue
            state,action,tactile=load_episode(path,modality,stats,c.get('neutralize_hand_placeholders',False))
            maps={k:np.load(images/f'episode_{eid:06d}_{k}.npy',mmap_mode='r') for k in ('dino','siglip')}
            assert all(v.shape==(len(state),2,3,224,224) for v in maps.values())
            self.episodes[eid]=(state,action,tactile,maps)
            self.indices.extend((eid,t) for t in range(3,len(state)-39))
        assert self.indices

    def __len__(self): return len(self.indices)

    def __getitem__(self,index):
        eid,t=self.indices[index]; state,action,tactile,maps=self.episodes[eid]
        if self.is_notac:
            b=dict(actions=action[t:t+40],state_current=state[t])
            for k,v in maps.items(): b['current_'+k]=v[t]
            return {k:torch.from_numpy(np.array(v,dtype=np.float32,copy=True)) for k,v in b.items()}
        b=dict(actions=action[t:t+40],state_current=state[t],tactile_history=tactile[t-3:t+1],
               tactile_future=tactile[t+1:t+5],state_future=state[t+1:t+5])
        for k,v in maps.items(): b['current_'+k]=v[t]; b['future_'+k]=v[t+1:t+5]
        return {k:torch.from_numpy(np.array(v,dtype=np.float32,copy=True)) for k,v in b.items()}
