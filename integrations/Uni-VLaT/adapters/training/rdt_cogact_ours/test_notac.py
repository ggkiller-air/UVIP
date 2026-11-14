"""NoTac must remove branches, not merely zero their inputs or loss weights."""
import copy
import json
import os
import sys
from pathlib import Path
import pytest
import torch
from .test_contract import build_rdt, rdt_batch, CONFIG, ROOT
from .cogact import CogACTOursHead
from .notac import audit_notac, validate_method


def config():
    torch.set_num_threads(2)
    c=json.loads(CONFIG.read_text())
    c.update(method='notac',use_tactile=False,temporal=False,predictor_source=None,
             prediction_targets={},tactile_history_offsets=[],future_offsets=[],
             lambda_tactile=0.,lambda_state=0.,lambda_vision=0.)
    return c


def check(model,batch):
    audit_notac(model)
    model.train()
    loss,parts=model(**batch)
    torch.testing.assert_close(loss,parts['action'])
    assert all(parts[k].item()==0 for k in ('tactile','state','vision'))
    loss.backward()
    assert any(p.grad is not None for p in model.state_only.parameters())
    torch.optim.AdamW(model.parameters(),lr=.001).step()
    model.eval()
    reference=model(**batch)[0]
    poison=copy.deepcopy(batch)
    for key in ('tactile_history','tactile_future','state_future','vision_future'):
        poison[key]=torch.full_like(poison[key],float('nan'))
    torch.testing.assert_close(model(**poison)[0],reference,rtol=0,atol=0)
    for key in ('tactile_history','tactile_future','state_future','vision_future'): poison.pop(key)
    torch.testing.assert_close(model(**poison)[0],reference,rtol=0,atol=0)
    original={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(original,strict=True)
    torch.testing.assert_close(model(**poison)[0],reference,rtol=0,atol=0)


def test_notac_rdt():
    m=build_rdt(config()); b=rdt_batch(); check(m,b)
    sampled=m.sample_actions(**{k:b[k] for k in ('language','language_mask','image_features','state_current')})
    assert sampled.shape==(2,40,78) and torch.isfinite(sampled).all() and (sampled[:,:,64:]==0).all()


def test_notac_cogact():
    sys.path.insert(0,os.environ.get('COGACT_REPO',str(ROOT.parent/'training/cogact')))
    from action_model.models import DiT
    from action_model import create_diffusion
    class AM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net=DiT(in_channels=7,hidden_size=64,depth=2,num_heads=4,token_size=4096,future_action_window_size=15)
            self.in_channels=7
            self.diffusion=create_diffusion('',diffusion_steps=100,sigma_small=True,learn_sigma=False)
    m=CogACTOursHead(AM(),config(),vision_dim=24,branch_options=dict(state_dim=32,hidden_dim=32))
    b=rdt_batch()
    for key in ('language','language_mask','image_features'): b.pop(key)
    b['cognition']=torch.randn(2,1,4096)
    check(m,b)


def test_reject_partially_disabled_notac():
    c=config(); c['lambda_tactile']=.05
    with pytest.raises(AssertionError): validate_method(c)
    c=config(); c['temporal']=True
    with pytest.raises(AssertionError): validate_method(c)
