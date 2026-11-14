import copy
import importlib.util
import json
import sys
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.model.modules.action_model.tactile_jepa import TactileEncoder, VALID_IDX, latent_prediction_target
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead
from starVLA.training.sweep_absolute_contract import validate_sweep_absolute_contract
from starVLA.training.trainer_utils.config_tracker import wrap_config

ROOT = Path('/localssd/Uni_VLaT')

def config():
    return OmegaConf.load(ROOT/'runtime/starvla_absolute_queue/config.yaml')

def test_exact_gr00t_preprocessing_and_invariance():
    cfg = config()
    p = OmegaConf.to_container(cfg.framework.action_model.tactile_preprocess)
    enc = TactileEncoder(32, hidden_dim=16, num_tokens=2, num_heads=2, preprocess=p)
    raw = torch.randint(0, 256, (8, 768), dtype=torch.uint8)
    actual = enc.select_and_normalize(raw)
    assert actual.shape == (8, 146)
    with tempfile.TemporaryDirectory() as td:
        np.save(Path(td)/'raw.npy',raw.numpy())
        script = '''
import json,sys,torch,numpy as np
sys.path.insert(0,'/localssd/Uni_VLaT/Isaac-GR00T')
from gr00t.model.modules.tactile_encoder import TactileEncoder
p=json.load(open('/localssd/Uni_VLaT/experiment_configs/tactile_preprocess/desk_sweep_only_tac_right_axial_cols.json'))
idx=json.loads(sys.argv[2])
enc=TactileEncoder(raw_dim=768,valid_idx=idx,region_sizes=[48,40,8,4,8,4,256,256],embed_dim=32,hidden_dim=16,num_tokens=2,num_heads=2,deadband=p['deadband'],region_scales=p['region_scales'],region_mask=p['region_mask'],representation=p['representation'],circular_axis='cols',axial_top_k=3)
raw=torch.from_numpy(np.load(sys.argv[1]+'/raw.npy'))
np.save(sys.argv[1]+'/expected.npy',enc.select_and_normalize(raw).detach().numpy())
'''
        subprocess.run([str(ROOT/'.venv/bin/python'),'-c',script,td,json.dumps(list(VALID_IDX))],check=True)
        torch.testing.assert_close(actual,torch.from_numpy(np.load(Path(td)/'expected.npy')),rtol=0,atol=0)
    changed = raw.clone();changed[:,256:512]=255-raw[:,256:512]
    assert torch.equal(actual, enc.select_and_normalize(changed))
    right_idx=torch.tensor(VALID_IDX[-256:])
    changed[:,right_idx]=raw[:,right_idx].reshape(8,16,16).roll(5,-1).reshape(8,256)
    torch.testing.assert_close(actual,enc.select_and_normalize(changed),rtol=0,atol=0)
    assert torch.equal(latent_prediction_target(torch.ones(2,4,32),torch.full((2,32),99.),False),torch.ones(2,4,32))

def test_resolved_config_real_head_and_forward_backward():
    torch.set_num_threads(2)
    cfg=config();validate_sweep_absolute_contract(cfg)
    # Real configuration, CPU only: checks resolved settings without touching live GPUs.
    full = FlowmatchingActionHead(wrap_config(copy.deepcopy(cfg)))
    assert full.use_delta_targets is False
    assert (full.lambda_tactile,full.lambda_state,full.lambda_vision)==(.05,.005,.005)
    assert full.tactile_encoder.per_region.region_sizes==(48,40,8,4,8,4,34)
    del full
    # Same target/preprocessing logic with a small DiT for numerical CPU regression.
    spec=importlib.util.spec_from_file_location('tiny_config',Path(__file__).with_name('test_tactile_jepa.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tiny=module._action_config('dream',True,True)
    a=tiny.framework.action_model
    a.use_delta_targets=False;a.lambda_tactile=.05;a.lambda_state=.005;a.lambda_vision=.005
    a.tactile_preprocess=cfg.framework.action_model.tactile_preprocess
    model=FlowmatchingActionHead(wrap_config(tiny))
    assert abs(float(model.tactile_input_gate_logit.sigmoid())-.1)<1e-6
    x=torch.randint(0,256,(2,6,768),dtype=torch.uint8)
    v=torch.randn(2,7,64);s=torch.randn(2,1,5);acts=torch.randn(2,4,6)
    kw=dict(tactile=x,future_state=torch.randn(2,2,5),future_vision_target=torch.randn(2,2,64))
    losses=model(v,acts,s,**kw)
    total=losses['action_loss']+.05*losses['tactile_loss']+.005*losses['state_jepa_loss']+.005*losses['vision_jepa_loss']
    assert torch.isfinite(total);total.backward()
    assert model.tactile_input_gate_logit.grad is not None
    assert torch.isfinite(model.tactile_input_gate_logit.grad)
    assert all(p.grad is None for p in model.tactile_target_encoder.parameters())
    model.eval()
    for seed in [13]:
        torch.manual_seed(seed);first=model(v,acts,s,**kw)['action_loss']
        kw['tactile']=x.clone();kw['tactile'][:,4:]=0
        kw['future_state']*=0;kw['future_vision_target']*=0
        torch.manual_seed(seed);second=model(v,acts,s,**kw)['action_loss']
        torch.testing.assert_close(first,second,rtol=0,atol=0)
    assert torch.isfinite(model.predict_action(v,state=s,tactile=x[:,:4])).all()

def test_real_dataset_sample_and_future_shapes():
    from starVLA.dataloader.gr00t_lerobot.data_config import UnitreeG1SonicDataConfig
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
    cfg=config();d=cfg.datasets.vla_data;dc=UnitreeG1SonicDataConfig()
    ds=LeRobotSingleDataset(dataset_path=ROOT/'data/desk_sweep',modality_configs=dc.modality_config_for(d),
        embodiment_tag=dc.embodiment_tag,transforms=dc.transform(),video_backend=d.video_backend,data_cfg=d)
    for idx in [0,100,int(ds.trajectory_lengths[0])-1]:
        sample=ds[idx]
        assert sample['tactile'].shape==(8,768)
        assert sample['action'].shape==(40,78)
        assert sample['state'].shape==(5,46)
        assert len(sample['future_images'])==4 and len(sample['image'])==2
        assert sample['tactile'].dtype==np.uint8
