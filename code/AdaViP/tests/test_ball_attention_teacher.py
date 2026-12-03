"""Check the two independent warmup gradients and the transition to action training."""
import hydra
import torch

from test_usb_dropout import batch_and_normalizer
from test_usb_uvip import tiny


def test_attention_teacher_warmup_and_inference(tmp_path):
    cfg = tiny(tmp_path, 'A')
    obs = cfg.shape_meta.obs
    cfg.shape_meta.obs = {'front': obs.wrist, 'right_tactile_camera_taxim': obs.right_tactile_camera_taxim,
                          'state': obs.state}
    cfg.shape_meta.action.shape = [7]
    cfg.policy.shape_meta = cfg.policy.obs_encoder.shape_meta = cfg.shape_meta
    module = 'adavip.manifeel.ball_attention_teacher'
    cfg.policy._target_ = module + '.TeacherAttentionPolicy'
    cfg.policy.obs_encoder._target_ = module + '.TeacherAttentionEncoder'
    cfg.policy.warmup_fusion = True
    model = hydra.utils.instantiate(cfg.policy)
    batch, normalizer = batch_and_normalizer(cfg)
    batch['action'] = torch.randn(3, 16, 7)
    batch['utility'] = torch.randn(3, 2)
    model.set_normalizer(normalizer)
    ids = torch.zeros(3, dtype=torch.long)
    model.configure_epoch(0, 1)
    enc = model.obs_encoder
    normalized = model.normalizer.normalize(batch['obs'])
    projected, utility, target = enc.alignment_features(normalized)
    assert target.shape == projected.shape == (3, 2 * (2 * enc.image_feature_dim + 7))
    assert not target.requires_grad
    assert not any(p.requires_grad for p in model.model.parameters())
    assert not any(p.requires_grad for p in enc.image_encoders.parameters())
    (projected - target).square().mean().backward()
    assert enc.condition_projection.weight.grad.norm() > 0 and enc.attention.in_proj_weight.grad.norm() > 0
    assert all(p.grad is None for p in (*enc.fusion.parameters(), *enc.utility_predictor.parameters()))
    model.zero_grad(set_to_none=True)
    model.losses(batch, ids).mean().backward()
    assert enc.fusion[0].weight.grad.norm() > 0 and enc.utility_predictor[0].weight.grad.norm() > 0
    model.configure_epoch(1, 1)
    model.zero_grad(set_to_none=True)
    model.losses(batch, ids).mean().backward()
    assert 'alignment_loss' not in model.last_metrics and model.last_metrics['action_loss'] > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.model.parameters())
    assert model.predict_action(batch['obs'])['action'].shape == (3, 8, 7)
