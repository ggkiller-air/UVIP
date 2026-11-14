"""CPU architecture tests with reduced-width models."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from .ours import OursBranches
from .rdt import RDTOurs
from .cogact import CogACTOursHead

ROOT=Path(__file__).resolve().parents[2]
CONFIG=Path(os.environ.get('UNIVLAT_CONTRACT_DIR',str(ROOT/'experiment_configs/rdt_cogact_sweep_ours_20260926')))/'training_contract.json'

@pytest.fixture
def contract():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    return json.loads(CONFIG.read_text())

def small_branches(c):
    return OursBranches(c,64,24,tactile_dim=32,state_dim=32,hidden_dim=32)

def test_absolute_teachers_and_left_sleeve_mask(contract):
    branch=small_branches(contract).eval()
    history=torch.randint(0,256,(2,4,768)).float()
    state=torch.randn(2,46)
    a,_=branch.context(history,state)
    mutated=history.clone(); mutated[:,:,256:512]=255-mutated[:,:,256:512]
    b,_=branch.context(mutated,state)
    if contract['tactile_preprocessing']['tactile_region_mask'][6] == 0:
        torch.testing.assert_close(a,b)
    else:
        assert not torch.allclose(a,b), 'Active left sleeve must influence context'
    tf=torch.randint(0,256,(2,4,768)).float()
    sf=torch.randn(2,4,46); vf=torch.randn(2,4,24,requires_grad=True)
    targets=branch.targets(tf,sf,vf)
    torch.testing.assert_close(targets['tactile'],branch.teacher_tactile.encode_pooled(tf))
    torch.testing.assert_close(targets['state'],branch.teacher_state(sf))
    torch.testing.assert_close(targets['vision'],vf.detach())
    assert all(not x.requires_grad for x in targets.values())

def test_branch_weights_gradients_and_teacher_update(contract):
    branch=small_branches(contract).train()
    targets=branch.targets(torch.randint(0,256,(2,4,768)).float(),torch.randn(2,4,46),torch.randn(2,4,24))
    post=torch.randn(2,8,64,requires_grad=True)
    total,parts=branch.losses(post,targets)
    torch.testing.assert_close(total,.05*parts['tactile']+.005*parts['state']+.005*parts['vision'])
    total.backward()
    assert torch.isfinite(total) and post.grad.abs().sum()>0
    for head in branch.predictors.values():
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())
    assert all(p.grad is None for p in branch.teacher_tactile.parameters())
    teacher=next(branch.teacher_state.parameters()); student=next(branch.state.parameters())
    old=teacher.detach().clone()
    with torch.no_grad(): student.add_(1)
    branch.update_teachers()
    torch.testing.assert_close(teacher,old*.99+student.detach()*.01)

def test_reject_delta_config(contract):
    contract['prediction_targets']['tactile']='delta'
    with pytest.raises(AssertionError): small_branches(contract)

def test_back_task_ignores_both_sleeves_and_responds_to_back(contract):
    if contract['task']!='back_push_walk': pytest.skip('Back-Tap task-specific assertion')
    branch=small_branches(contract).eval()
    h=torch.zeros(2,4,768); s=torch.randn(2,46)
    a,_=branch.context(h,s)
    h[:,:,256:]=200
    b,_=branch.context(h,s)
    torch.testing.assert_close(a,b)
    idx=contract['tactile_preprocessing']['tactile_valid_idx'][48:88]
    h[:,:,idx]=35
    c,_=branch.context(h,s)
    assert not torch.allclose(a,c),'Back tactile must influence policy context'

def test_hug_responds_to_each_sleeve(contract):
    if contract['task'] not in ('hug', 'basket_loading', 'composed'): pytest.skip('Bilateral task-specific assertion')
    branch=small_branches(contract).eval()
    h=torch.zeros(2,4,768); s=torch.randn(2,46)
    baseline,_=branch.context(h,s)
    for start in (256,512):
        changed=h.clone(); changed[:,:,start:start+256]=35
        response,_=branch.context(changed,s)
        assert not torch.allclose(baseline,response), f'Sleeve {start} must influence context'

def test_no_hands_padding_preserves_all_body_values():
    import numpy as np
    from .no_hands import neutralize_hand_placeholders
    rng=np.random.default_rng(42)
    s=rng.normal(size=(4,46)).astype('float32'); a=rng.normal(size=(4,78)).astype('float32')
    old_s=s.copy(); old_a=a.copy()
    ns,na,counts=neutralize_hand_placeholders(s,a)
    np.testing.assert_array_equal(ns[:,:29],s[:,:29]); np.testing.assert_array_equal(ns[:,43:],s[:,43:])
    np.testing.assert_array_equal(na[:,:64],a[:,:64])
    assert not ns[:,29:43].any() and not na[:,64:].any()
    assert counts==dict(state_nonzero_values=56,action_nonzero_values=56)
    np.testing.assert_array_equal(s,old_s); np.testing.assert_array_equal(a,old_a)

def build_rdt(contract):
    sys.path.insert(0,os.environ.get('RDT_REPO',str(ROOT.parent/'training/rdt')))
    from models.rdt_runner import RDTRunner
    config=dict(rdt=dict(hidden_size=64,depth=2,num_heads=4),lang_adaptor='mlp2x_gelu',
                img_adaptor='mlp2x_gelu',state_adaptor='mlp3x_gelu',
                noise_scheduler=dict(num_train_timesteps=100,num_inference_timesteps=5,
                                     beta_schedule='squaredcos_cap_v2',prediction_type='sample',clip_sample=False))
    runner=RDTRunner(action_dim=128,pred_horizon=64,config=config,lang_token_dim=32,img_token_dim=24,
                     state_token_dim=128,max_lang_cond_len=12,img_cond_len=24,dtype=torch.float32)
    return RDTOurs(runner,contract,branch_options=dict(tactile_dim=32,state_dim=32,hidden_dim=32))

def rdt_batch():
    return dict(actions=torch.randn(2,40,78), language=torch.randn(2,5,32),language_mask=torch.ones(2,5,dtype=torch.bool),
                image_features=torch.randn(2,8,24),state_current=torch.randn(2,46),tactile_history=torch.randint(0,256,(2,4,768)).float(),
                tactile_future=torch.randint(0,256,(2,4,768)).float(),state_future=torch.randn(2,4,46),vision_future=torch.randn(2,4,24),
                noise=torch.randn(2,40,78),timesteps=torch.tensor([20,50]))

def test_rdt_forward_backward_reload_and_causal_boundary(contract):
    m=build_rdt(contract).train(); batch=rdt_batch()
    total,parts=m(**batch)
    assert torch.isfinite(total)
    total.backward()
    assert next(m.ours.temporal.parameters()).grad is not None
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4)
    old=m.runner.model.final_layer.ffn_final.fc2.weight.detach().clone()
    opt.step(); m.ours.update_teachers()
    assert not torch.equal(old,m.runner.model.final_layer.ffn_final.fc2.weight)
    m.eval()
    args=[batch[k] for k in ['noise','timesteps','language','language_mask','image_features','state_current','tactile_history']]
    out,post=m.denoise(*args)
    assert out.shape==(2,40,78) and post.shape==(2,8,64)
    # Future targets are not arguments to denoise: changing them cannot affect actions.
    batch['tactile_future'].fill_(255); batch['state_future'].fill_(123)
    out2,_=m.denoise(*args); torch.testing.assert_close(out,out2)
    other=build_rdt(contract).eval(); other.load_state_dict(m.state_dict(),strict=True)
    out3,_=other.denoise(*args); torch.testing.assert_close(out,out3)
    sampled=other.sample_actions(batch['language'],batch['language_mask'],batch['image_features'],batch['state_current'],batch['tactile_history'])
    assert sampled.shape==(2,40,78) and torch.all(sampled[:,:,64:]==0)

def test_cogact_only_replaces_embodiment_layers(contract):
    sys.path.insert(0,os.environ.get('COGACT_REPO',str(ROOT.parent/'training/cogact')))
    from action_model.models import DiT
    from action_model import create_diffusion
    net=DiT(in_channels=7,hidden_size=64,depth=2,num_heads=4,token_size=4096,future_action_window_size=15)
    class AM(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.net=net; self.in_channels=7
            self.diffusion=create_diffusion('',diffusion_steps=100,sigma_small=True,learn_sigma=False)
    original={k:v.clone() for k,v in net.blocks.state_dict().items()}
    m=CogACTOursHead(AM(),contract,vision_dim=24,branch_options=dict(tactile_dim=32,state_dim=32,hidden_dim=32))
    for k,v in m.action_model.net.blocks.state_dict().items(): torch.testing.assert_close(v,original[k])
    data=rdt_batch()
    for k in ['language','language_mask','image_features']: data.pop(k)
    data['cognition']=torch.randn(2,1,4096)
    total,_=m(**data); assert torch.isfinite(total); total.backward()
    assert m.ours.input_gate.grad is not None
    assert m.action_model.net.final_layer.linear.weight.grad.abs().sum()>0
