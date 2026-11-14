"""UVIP checks with real, reduced Qwen3-VL and native GR00T action modules."""
import copy

import pytest
import torch
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7ActionHead
from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
from gr00t.uvip.model import condition_forward, install_uvip, paired_utilities
from gr00t.uvip.modules import UtilityModulation, film


def tiny_model(tactile=False,dream=False):
    cfg = Gr00tN1d7Config(backbone_embedding_dim=64, hidden_size=64, input_embedding_dim=64,
        max_state_dim=7, max_action_dim=7, action_horizon=4, state_history_length=1,
        num_inference_timesteps=2, max_num_embodiments=4, max_seq_len=32,
        use_alternate_vl_dit=False, use_vlln=True, state_dropout_prob=0,
        use_tactile=tactile, use_tactile_dream=dream, tactile_raw_dim=8,
        tactile_valid_idx=None, tactile_hidden_dim=32, n_tactile_tokens=2,
        use_tactile_temporal=dream, tactile_history_length=4,
        dream_state=dream,dream_vision=dream,use_delta_targets=dream,tactile_use_delta_targets=False,
        uvip_lora_rank=2, uvip_context_dim=16,
        vl_self_attention_cfg=None,
        diffusion_model_cfg=dict(positional_embeddings=None, num_layers=2,
            num_attention_heads=2, attention_head_dim=32, norm_type='ada_norm',
            dropout=0, final_dropout=False, output_dim=64, interleave_self_attention=True))
    model = Gr00tN1d7.__new__(Gr00tN1d7)
    nn.Module.__init__(model)
    model.config = cfg
    backbone = Qwen3Backbone.__new__(Qwen3Backbone)
    nn.Module.__init__(backbone)
    qcfg = Qwen3VLConfig(text_config=dict(vocab_size=32, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rope_scaling=dict(rope_type='default', mrope_section=[2,3,3]), use_cache=False),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=2, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64,
            num_position_embeddings=16, deepstack_visual_indexes=[0,1]),
        image_token_id=6, video_token_id=9, vision_start_token_id=7, vision_end_token_id=8)
    backbone.model = Qwen3VLForConditionalGeneration(qcfg)
    backbone.tune_llm = backbone.tune_visual = False
    model.backbone = backbone
    model.action_head = Gr00tN1d7ActionHead(cfg)
    model.eval().requires_grad_(False)
    ids = torch.tensor([[1,7,6,6,6,6,8,7,6,6,6,6,8,3,4]])
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
        pixel_values=torch.randn(32,24), image_grid_thw=torch.tensor([[1,4,4],[1,4,4]]),
        state=torch.randn(1,1,7), action=torch.randn(1,4,7), action_mask=torch.ones(1,4,7),
        embodiment_id=torch.tensor([0]), _flow_noise=torch.randn(1,4,7), _flow_time=torch.tensor([0.4]))
    if tactile:
        batch['tactile'] = torch.randn(1,8 if dream else 1,8)
    if dream:
        batch['state']=torch.randn(1,5,7)
        batch['future_pixel_values']=torch.randn(128,24)
        batch['future_image_grid_thw']=torch.tensor([[1,4,4]]*8)
    return model, batch


@pytest.mark.parametrize('tactile', [False, True])
def test_native_full_identity_and_inference(tactile):
    torch.manual_seed(12)
    model, batch = tiny_model(tactile)
    native = model(batch)['action_loss']
    torch.testing.assert_close(condition_forward(model,batch)['action_loss'], native, rtol=0, atol=0)
    observation = {k:v for k,v in batch.items() if k not in {'action','action_mask','_flow_noise','_flow_time'}}
    torch.manual_seed(5)
    original_actions = model.get_action(observation)['action_pred']
    install_uvip(model)
    model.eval()
    torch.testing.assert_close(model(batch)['action_loss'], native, rtol=0, atol=0)
    torch.manual_seed(5)
    torch.testing.assert_close(model.get_action(observation)['action_pred'], original_actions, rtol=0, atol=0)


@pytest.mark.parametrize('removal', ['V1','V2','vision','P','L','T'])
def test_removed_input_cannot_leak_via_bias_or_deepstack(removal):
    model, batch = tiny_model(True)
    changed = {k:v.clone() for k,v in batch.items()}
    if removal in {'V1','vision'}: changed['pixel_values'][:16] += 100
    if removal in {'V2','vision'}: changed['pixel_values'][16:] -= 100
    if removal == 'P': changed['state'] += 100
    if removal == 'T': changed['tactile'] += 100
    if removal == 'L': changed['input_ids'][:,-2:] = torch.tensor([20,21])
    a = condition_forward(model,batch,removal=removal)['action_loss']
    b = condition_forward(model,changed,removal=removal)['action_loss']
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert not model.backbone.model.language_model._forward_pre_hooks


def test_observation_only_utility_and_action_gradient_isolation():
    model,batch = tiny_model(True)
    install_uvip(model)
    model.eval()
    # Nonzero FiLM is needed to test the gradient routes past its zero last layer.
    for head in model.uvip.film.values(): nn.init.normal_(head.weight,std=.01)
    first = model(batch)
    changed = dict(batch, action=batch['action']+10, _flow_noise=batch['_flow_noise']-5,
                   _flow_time=torch.tensor([.9]), future_pixel_values=torch.randn(64,24))
    torch.testing.assert_close(first['uvip_utility'], model(changed)['uvip_utility'],rtol=0,atol=0)
    first['loss'].backward()
    assert all(p.grad is None for p in model.uvip.predictor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.uvip.context.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())
    model.zero_grad(set_to_none=True)
    model(batch)['uvip_utility'].square().mean().backward()
    assert all(p.grad is None for p in model.uvip.context.parameters())
    assert any(p.grad is not None for p in model.uvip.predictor.parameters())


def test_paired_draws_and_strict_restore(tmp_path):
    teacher,batch = tiny_model()
    noise = torch.stack([batch['_flow_noise'], batch['_flow_noise']*.5])
    times = torch.tensor([[.2],[.8]])
    utility,variance = paired_utilities(teacher,batch,noise,times)
    assert utility.shape == variance.shape == (1,5)
    assert torch.isfinite(utility).all() and (variance>=0).all()
    clone = copy.deepcopy(teacher)
    install_uvip(teacher)
    install_uvip(clone)
    teacher.train()
    batch['uvip_target'] = utility
    optimizer=torch.optim.AdamW([p for p in teacher.parameters() if p.requires_grad],lr=.001)
    loss=teacher(batch).loss
    assert torch.isfinite(loss)
    loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
    state=copy.deepcopy(teacher.state_dict());optim=copy.deepcopy(optimizer.state_dict())
    clone.load_state_dict(state,strict=True)
    other=torch.optim.AdamW([p for p in clone.parameters() if p.requires_grad],lr=.001)
    other.load_state_dict(optim);clone.train()
    torch.manual_seed(9);teacher(batch).loss.backward();optimizer.step()
    torch.manual_seed(9);clone(batch).loss.backward();other.step()
    for k,v in teacher.state_dict().items():
        torch.testing.assert_close(v,clone.state_dict()[k],rtol=0,atol=0)


def test_eval_preprocessing_never_places_future_images_in_policy_prompt():
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    processor=object.__new__(Gr00tN1d7Processor)
    processor.use_albumentations=False
    processor.dream_vision=True
    processor.vision_horizon=2
    processor.training=False
    processor._apply_vlm_processing=lambda images,language:{'current_images':images.copy()}
    frames=[torch.full((3,4,4),i,dtype=torch.uint8) for i in range(3)]
    result=processor._get_vlm_inputs(['left','right'],{'left':frames,'right':frames},None,lambda x:x,'sweep')
    assert result['current_images'].shape==(2,3,4,4)
    assert (result['current_images']==0).all()
    assert len(result['future_images'])==4


def test_per_window_noise_does_not_depend_on_batch_partition():
    from gr00t.uvip.labels import draw_samples
    cfg=Gr00tN1d7Config(max_action_dim=7,action_horizon=4)
    a,t=draw_samples(cfg,[(2,4),(3,8)],8,42,'cpu',torch.float32)
    b,s=draw_samples(cfg,[(3,8)],8,42,'cpu',torch.float32)
    torch.testing.assert_close(a[:,1],b[:,0],rtol=0,atol=0)
    torch.testing.assert_close(t[:,1],s[:,0],rtol=0,atol=0)


def test_label_bank_rejects_wrong_teacher_and_corruption(tmp_path):
    import numpy as np
    from gr00t.uvip.config import atomic_json,digest
    from gr00t.uvip.labels import LabelBank,identity
    contract={'teacher':'A'};cid=identity(contract)
    atomic_json(tmp_path/'contract.json',{'contract':contract,'id':cid})
    np.savez(tmp_path/'part.npz',contract_id=cid,windows=np.array([[0,2]]),utility=np.array([[-2.,1.]],dtype=np.float32))
    atomic_json(tmp_path/'complete.json',{'contract_id':cid,'count':1,'utility_rms':[2.,1.],
        'shards':{'part.npz':digest(tmp_path/'part.npz')},'smoke':False})
    bank=LabelBank(tmp_path,expected_id=cid)
    torch.testing.assert_close(bank.get(0,2),torch.tensor([-2.,1.]))
    with pytest.raises(ValueError,match='identity'): LabelBank(tmp_path,expected_id='wrong')
    with pytest.raises(ValueError,match='Missing'): bank.get(0,3)
    (tmp_path/'part.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt'): LabelBank(tmp_path)


def test_portable_hf_checkpoint_restores_uvip_without_teacher(tmp_path, monkeypatch):
    # Repository-wide test defaults skip HF weight loading; this test must
    # exercise the actual saved weights, independent of the invoking shell.
    monkeypatch.setenv('GROOT_SKIP_HF_MODEL_WEIGHTS', '0')
    from unittest.mock import patch
    model,batch=tiny_model(True)
    backbone=copy.deepcopy(model.backbone)
    install_uvip(model)
    model.eval()
    # Make restoration exercise trained adapters, not just identity zeros.
    for layer in model.uvip.film.values(): nn.init.normal_(layer.bias,std=.01)
    before=model(batch)['action_loss']
    model.save_pretrained(tmp_path)
    with patch('gr00t.model.gr00t_n1d7.gr00t_n1d7.get_backbone_cls',
               return_value=lambda **kwargs:copy.deepcopy(backbone)), \
         patch('gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.Gr00tN1d7DataCollator'):
        restored,info=Gr00tN1d7.from_pretrained(tmp_path,output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys']
    restored.eval()
    torch.testing.assert_close(before,restored(batch)['action_loss'],rtol=0,atol=0)


def test_ours_keeps_all_auxiliary_losses_and_future_targets_cannot_change_utility():
    model,batch=tiny_model(True,True)
    install_uvip(model)
    model.train()
    batch['uvip_target']=torch.randn(1,6)
    output=model(batch)
    for key in ('loss','utility_loss','tactile_loss','state_jepa_loss','vision_jepa_loss'):
        assert key in output and torch.isfinite(output[key]).all()
    changed={key:value.clone() for key,value in batch.items()}
    changed['state'][:,1:]+=10
    changed['tactile'][:,4:]-=10
    changed['future_pixel_values']+=10
    torch.testing.assert_close(output['uvip_utility'],model(changed)['uvip_utility'],rtol=0,atol=0)
    output.loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if '.up.weight' in n)


def test_label_generation_resume_and_train_only_rms(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from gr00t.uvip.labels import generate_labels
    teacher,batch=tiny_model()
    dataset=SimpleNamespace(processor=SimpleNamespace(eval=lambda:None),episode_loader={0:None},
        get_datapoint=lambda episode,frame:batch)
    contract={'smoke':False,'windows':[[0,2]],'settings':{'draws':2,'seed':4,
        'label_shard_size':1,'label_batch_size':1,'rms_floor':1e-6}}
    bank=generate_labels(teacher,dataset,lambda rows:{'inputs':rows[0]},tmp_path,contract)
    values=torch.stack([bank.get(0,0),bank.get(0,1)])
    torch.testing.assert_close(bank.rms,values.square().mean(0).sqrt().clamp_min(1e-6))
    again=generate_labels(teacher,dataset,lambda rows:{'inputs':rows[0]},tmp_path,contract)
    torch.testing.assert_close(bank.get(0,1),again.get(0,1),rtol=0,atol=0)


def test_statistics_do_not_fit_held_out_episodes(tmp_path):
    import json
    import pandas as pd
    from gr00t.configs.base_config import Config
    from gr00t.uvip.config import fit_training_statistics,atomic_json
    (tmp_path/'meta').mkdir()
    (tmp_path/'data/chunk-000').mkdir(parents=True)
    atomic_json(tmp_path/'meta/info.json',{'features':{'x':{'dtype':'float32'}},
        'data_path':'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'})
    (tmp_path/'meta/episodes.jsonl').write_text('\n'.join(json.dumps({'episode_index':i}) for i in range(2)))
    for i in range(2):
        pd.DataFrame({'x':[i*1000.,i*1000.+2]}).to_parquet(tmp_path/f'data/chunk-000/episode_{i:06d}.parquet')
    config=Config();config.training.eval_strategy='steps';config.training.eval_set_split_ratio=.5
    fit_training_statistics(tmp_path,config)
    receipt=json.loads((tmp_path/'meta/uvip_train_only_statistics.json').read_text())
    train_id=receipt['source']['train_episode_ids'][0]
    heldout=receipt['source']['validation_episode_ids'][0]
    assert json.loads((tmp_path/'meta/stats.json').read_text())['x']['mean']==[train_id*1000.+1]
    pd.DataFrame({'x':[-999999.,999999.]}).to_parquet(tmp_path/f'data/chunk-000/episode_{heldout:06d}.parquet')
    before=(tmp_path/'meta/stats.json').read_bytes()
    fit_training_statistics(tmp_path,config)
    assert (tmp_path/'meta/stats.json').read_bytes()==before


def test_six_recipes_match_training_and_checkpoint_budgets():
    from gr00t.uvip.config import REPO,read_recipe
    paths=sorted((REPO/'training/gr00t/examples/uvip').glob('*.json'))
    assert len(paths)==6
    recipes=[read_recipe(path) for path in paths]
    assert all(recipe['training']==recipes[0]['training'] for recipe in recipes)
    assert {(r['task'],r['route']) for r in recipes}=={
        (t,r) for t in ('sweep','basket_loading','composed') for r in ('gr00t_native','univlat_ours')}
