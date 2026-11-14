"""Episode-safe SONIC windows with training-split normalization."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from .no_hands import neutralize_hand_placeholders

STATE_ORDER=('left_leg','right_leg','waist','left_arm','right_arm','left_hand','right_hand','projected_gravity')

def load_episode(path,modality,stats,neutralize_hands=False):
    table=pq.read_table(path)
    def array(k): return np.asarray(table[k].to_pylist(),dtype=np.float32)
    parts=[]
    for name in STATE_ORDER:
        spec=modality['state'][name]
        parts.append(array(spec.get('original_key','observation.state'))[:,spec['start']:spec['end']])
    state=np.concatenate(parts,-1)
    action=np.concatenate([array(k) for k in ('action.motion_token','teleop.left_hand_joints','teleop.right_hand_joints')],-1)
    tactile=np.concatenate([array('observation.tactile_'+k) for k in ('vest','left_arm','right_arm')],-1)
    assert state.shape[1]==46 and action.shape[1]==78 and tactile.shape[1]==768
    if neutralize_hands:
        state, action, _ = neutralize_hand_placeholders(state, action)
    assert np.all(action[:,64:]==0)
    for name,x in [('state',state),('actions',action)]:
        x-=np.asarray(stats[name]['mean'],dtype=np.float32)
        x/=np.asarray(stats[name]['std'],dtype=np.float32)+1e-6
        assert np.isfinite(x).all()
    return state,action,tactile

class RDTFeatureDataset(Dataset):
    def __init__(self,dataset,assets,feature_dir,split='train'):
        dataset,assets,feature_dir=map(Path,(dataset,assets,feature_dir))
        self.contract=json.loads((assets/'training_contract.json').read_text())
        modality=json.loads((dataset/'meta/modality.json').read_text())
        stats=json.loads((assets/'norm_stats.json').read_text())
        feature_contract=json.loads((feature_dir/'READY.json').read_text())
        assert feature_contract['dataset_manifest_sha256']==__import__('hashlib').sha256((assets/'dataset_manifest.json').read_bytes()).hexdigest()
        assert feature_contract['vision_model']=='google/siglip-so400m-patch14-384'
        self.episodes={}; self.indices=[]
        for eid,p in enumerate(sorted((dataset/'data').rglob('*.parquet'))):
            isval=eid in self.contract['val_episode_ids']
            if (split=='val')!=isval: continue
            state,action,tactile=load_episode(p,modality,stats,self.contract.get('neutralize_hand_placeholders',False))
            features=np.load(feature_dir/f'episode_{eid:06d}.npy',mmap_mode='r')
            pooled=np.load(feature_dir/f'episode_{eid:06d}_pooled.npy',mmap_mode='r')
            assert features.shape==(len(state),2,729,1152)
            assert pooled.shape==(len(state),1152)
            self.episodes[eid]=(state,action,tactile,features,pooled)
            self.indices.extend((eid,t) for t in range(3,len(state)-39))
        assert self.indices
        lang=np.load(feature_dir/'language.npz')
        self.language=torch.from_numpy(lang['features'].astype(np.float32))
        self.language_mask=torch.from_numpy(lang['mask'].astype(bool))

    def __len__(self): return len(self.indices)

    def __getitem__(self,index):
        eid,t=self.indices[index]
        state,action,tactile,features,pooled=self.episodes[eid]
        if self.contract.get('method') == 'notac':
            result=dict(actions=action[t:t+40],state_current=state[t],image_features=features[t].reshape(1458,1152))
            return {**{k:torch.from_numpy(np.array(v,dtype=np.float32,copy=True)) for k,v in result.items()},
                    'language':self.language,'language_mask':self.language_mask}
        result=dict(actions=action[t:t+40],state_current=state[t],tactile_history=tactile[t-3:t+1],
                    tactile_future=tactile[t+1:t+5],state_future=state[t+1:t+5],
                    image_features=features[t].reshape(1458,1152),vision_future=pooled[t+1:t+5])
        result={k:torch.from_numpy(np.array(v,dtype=np.float32,copy=True)) for k,v in result.items()}
        return {**result,'language':self.language,'language_mask':self.language_mask}
