"""Gradient routing, initialization and exact continuation for USB UVIP."""
import copy
import hydra
import pytest
import torch
from adavip.manifeel.usb_uvip import USBUVIPWorkspace
from scripts.manifeel.train_single_task_teacher import make_config as base_config
from test_usb_dropout import batch_and_normalizer


def tiny(tmp_path, variant):
    cfg = base_config('usb_insertion','two',False,tmp_path/variant)
    for v in cfg.shape_meta.obs.values():
        if v.type == 'rgb': v.shape = [3,8,8]
    cfg.policy.shape_meta = cfg.policy.obs_encoder.shape_meta = cfg.shape_meta
    cfg.policy._target_ = 'adavip.manifeel.usb_uvip.USBUVIPPolicy'
    cfg.policy.obs_encoder._target_ = 'adavip.manifeel.usb_uvip.USBUVIPEncoder'
    cfg.policy.obs_encoder.variant = variant
    cfg.policy.obs_encoder.token_dim = 8
    cfg.policy.obs_encoder.image_feature_dim = 4
    cfg.policy.obs_encoder.rgb_model = {'_target_':'torch.nn.Sequential','_args_':[
        {'_target_':'torch.nn.Conv2d','in_channels':3,'out_channels':4,'kernel_size':1},
        {'_target_':'torch.nn.AdaptiveAvgPool2d','output_size':1},{'_target_':'torch.nn.Flatten'}]}
    cfg.policy.down_dims = [8,16]
    cfg.policy.n_groups = 4
    cfg.policy.kernel_size = 3
    cfg.policy.diffusion_step_embed_dim = 8
    cfg.policy.noise_scheduler.num_train_timesteps = 10
    cfg.policy.num_inference_steps = 2
    cfg.policy.utility_rms = [.1,.001]
    cfg.uvip = {'utility_warmup_epochs':int(variant in 'ACF')}
    cfg.training.device = 'cpu'
    cfg.training.num_epochs = 1000
    cfg.runtime.stop_after_epochs = 3
    cfg.runtime.checkpoint_every_epochs = 1
    cfg.runtime.checkpoint_every_steps = 0
    cfg.runtime.validate_every = 0
    cfg.runtime.archive_dir = str(tmp_path/f'{variant}_archive')
    cfg.dataloader.batch_size = 2
    cfg.dataloader.num_workers = cfg.val_dataloader.num_workers = 0
    return cfg


@pytest.mark.parametrize('variant',list('ABCDEF'))
def test_graph_gradient_routing_and_resnet_only_inheritance(tmp_path,variant):
    cfg = tiny(tmp_path,variant)
    policy = hydra.utils.instantiate(cfg.policy)
    batch,normalizer = batch_and_normalizer(cfg)
    batch['utility'] = torch.randn(3,2)*torch.tensor([.1,.001])
    policy.set_normalizer(normalizer)
    e = policy.obs_encoder
    for module,variants in [('utility_predictor','ACF'),('hypernets','ABEF'),
                             ('query_projection','AC'),('attention','ABCD'),('final_mlp','EF')]:
        assert (getattr(e,module) is not None) == (variant in variants)
    before = {n:p.clone() for n,p in policy.state_dict().items()}
    fake = {f'obs_encoder.key_model_map.{key}.{n}':torch.full_like(p,.2)
            for key,net in e.image_encoders.items() for n,p in net.state_dict().items()}
    policy.initialize_resnets(fake)
    for n,p in policy.state_dict().items():
        if not n.startswith('obs_encoder.image_encoders.'):
            torch.testing.assert_close(p,before[n],rtol=0,atol=0)
    policy.configure_epoch(0,cfg.uvip.utility_warmup_epochs)
    ids = torch.zeros(3,dtype=torch.long)
    policy.losses(batch,ids).mean().backward()
    if variant in 'ACF':
        assert all(p.grad is None for n,p in policy.named_parameters() if 'utility_predictor' not in n)
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in e.utility_predictor.parameters())
    policy.zero_grad(set_to_none=True)
    policy.configure_epoch(1,1)
    cond,u = e.encode_with_utility(policy.normalizer.normalize(batch['obs']))
    cond.square().mean().backward()
    if u is not None: assert all(p.grad is None for p in e.utility_predictor.parameters())
    policy.zero_grad(set_to_none=True)
    policy.losses(batch,ids).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.model.parameters())
    assert all(any(p.grad is not None for p in net.parameters()) for net in e.image_encoders.values())
    policy.eval()
    assert policy.predict_action(batch['obs'])['action'].shape == (3,8,6)


class TinyDataset:
    def __init__(self,cfg):
        torch.manual_seed(719)
        self.batch,self.normalizer = batch_and_normalizer(cfg)
        self.batch['utility'] = torch.randn(3,2)*torch.tensor([.1,.001])
        self.manifest = {'train_episodes':[0],'val_episodes':[1]}
    def __len__(self): return 3
    def __getitem__(self,i):
        return {'obs':{k:v[i] for k,v in self.batch['obs'].items()},
                'action':self.batch['action'][i],'utility':self.batch['utility'][i]}
    def get_normalizer(self): return self.normalizer
    def get_validation_dataset(self): return self


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('tactile', ['left_tactile_camera_taxim', 'right_tactile_camera_taxim'])
def test_ball_fusion_warmup_and_native_condition(tmp_path, direct, tactile):
    """Only fusion and predictor receive warmup gradients; native order is frame-major."""
    cfg = tiny(tmp_path, 'A')
    cfg.shape_meta.obs.front = cfg.shape_meta.obs.pop('wrist')
    cfg.shape_meta.obs = {'front': cfg.shape_meta.obs.front, tactile: cfg.shape_meta.obs.right_tactile_camera_taxim,
                          'state': cfg.shape_meta.obs.state}
    cfg.shape_meta.action.shape = [7]
    cfg.policy.shape_meta = cfg.policy.obs_encoder.shape_meta = cfg.shape_meta
    cfg.policy.obs_encoder.direct_condition = direct
    cfg.policy.warmup_fusion = True
    model = hydra.utils.instantiate(cfg.policy)
    batch, normalizer = batch_and_normalizer(cfg)
    batch['action'] = torch.randn(3, 16, 7)
    batch['utility'] = torch.randn(3, 2)
    model.set_normalizer(normalizer)
    ids = torch.zeros(3, dtype=torch.long)
    model.configure_epoch(0, 1)
    model.losses(batch, ids).mean().backward()
    gradients = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    expected = {n for n, p in model.named_parameters()
                if n.startswith(('obs_encoder.utility_predictor.', 'obs_encoder.fusion.'))}
    assert gradients == expected == {n for n, p in model.named_parameters() if p.requires_grad}
    model.configure_epoch(1, 1)
    model.zero_grad(set_to_none=True)
    obs = model.normalizer.normalize(batch['obs'])
    condition, utility = model.obs_encoder.encode_with_utility(obs)
    utility.sum().backward()
    assert all(p.grad is None for p in model.obs_encoder.fusion.parameters())
    if direct:
        enc = model.obs_encoder
        histories = enc.image_histories(obs)
        native = torch.cat((histories['front'], histories[tactile], obs['state']), -1)
        torch.testing.assert_close(condition, native.flatten(1), atol=0, rtol=0)
        assert enc.attention is None and enc.final_mlp is None
    model.losses(batch, ids).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.parameters())
    assert model.predict_action(batch['obs'])['action'].shape == (3, 8, 7)


@pytest.mark.parametrize('variant',['A','E','F'])
def test_exact_resume_across_warmup_and_stop(tmp_path,variant):
    cfg = tiny(tmp_path,variant)
    data = TinyDataset(cfg)
    first = USBUVIPWorkspace(cfg)
    first.run(data)
    split_cfg = copy.deepcopy(cfg)
    split_cfg.output_dir = str(tmp_path/'split')
    split_cfg.runtime.archive_dir = str(tmp_path/'split_archive')
    split = USBUVIPWorkspace(split_cfg)
    split.run(data,stop_after_steps=1)
    split_cfg.resume = str(tmp_path/'split/checkpoints/latest.ckpt')
    resumed = USBUVIPWorkspace(split_cfg)
    resumed.run(data)
    for branch in ('model','ema_model'):
        for n,p in getattr(first,branch).state_dict().items():
            torch.testing.assert_close(p,getattr(resumed,branch).state_dict()[n],rtol=0,atol=0)
    assert first.scheduler.state_dict() == resumed.scheduler.state_dict()
    assert first.global_step == resumed.global_step == 6
    assert first.epoch == resumed.epoch == 3
    for i,state in first.optimizer.state_dict()['state'].items():
        for k,v in state.items():
            torch.testing.assert_close(v,resumed.optimizer.state_dict()['state'][i][k],rtol=0,atol=0)
    assert len(list((tmp_path/'split_archive').glob('epoch*.ckpt'))) == 3
