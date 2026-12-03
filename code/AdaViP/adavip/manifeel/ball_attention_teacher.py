"""Original Ball Sorting attention with a learned adapter to the native teacher U-Net."""
from __future__ import annotations

import torch
from torch import nn
from diffusion_policy.common.pytorch_util import dict_apply

from adavip.manifeel.usb_uvip import USBUVIPEncoder, USBUVIPPolicy, USBUVIPWorkspace


class TeacherAttentionEncoder(USBUVIPEncoder):
    """Project the full A attention output to the frame-major native condition."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.variant != 'A' or self.direct_condition or self.image_keys != ('front', 'right_tactile_camera_taxim'):
            raise ValueError('Expected full A attention with the original Ball Sorting inputs')
        self.condition_dim = self.n_obs_steps * (2 * self.image_feature_dim + 7)
        self.condition_projection = nn.Linear(self.token_dim, self.condition_dim)

    def encode_with_utility(self, observations, *, train_fusion_from_utility=False):
        condition, utility = super().encode_with_utility(
            observations, train_fusion_from_utility=train_fusion_from_utility)
        return self.condition_projection(condition), utility

    def alignment_features(self, observations):
        """Build a detached native target from the frozen, verified teacher backbones in E1."""
        histories = self.image_histories(observations)
        state = observations['state']
        target = torch.cat([*(histories[k] for k in self.image_keys), state], dim=-1).flatten(1).detach()
        condition, utility = self.fuse_histories(histories, state, train_fusion_from_utility=True,
                                                 detach_action_context=True)
        return self.condition_projection(condition), utility, target


class TeacherAttentionPolicy(USBUVIPPolicy):
    """Align attention during E1, then apply the original UVIP training objective."""

    def configure_epoch(self, epoch, warmup_epochs):
        super().configure_epoch(epoch, warmup_epochs)
        if self.utility_only:
            enc = self.obs_encoder
            for layer in (enc.query_projection, enc.attention, enc.norm, enc.ff, enc.condition_projection):
                layer.requires_grad_(True)

    def losses(self, batch, condition_ids, noise=None, timesteps=None):
        if not self.utility_only:
            return super().losses(batch, condition_ids, noise, timesteps)
        if bool(condition_ids.any()):
            raise ValueError('Alignment requires full observations')
        condition, utility, target = self.obs_encoder.alignment_features(self.normalizer.normalize(batch['obs']))
        utility_loss = nn.functional.smooth_l1_loss(
            utility, batch['utility'].to(utility) / self.utility_rms, reduction='none').mean(-1)
        alignment_loss = (condition - target).square().mean(-1)
        self.last_metrics = {'alignment_loss': float(alignment_loss.detach().mean()),
                             'utility_loss': float(utility_loss.detach().mean()), 'action_loss': 0.,
                             'utility_only': False, 'alignment_warmup': True}
        return utility_loss + alignment_loss


class TeacherAttentionWorkspace(USBUVIPWorkspace):
    """Measure paired held-out alignment immediately before and after the frozen-teacher epoch."""

    @torch.no_grad()
    def alignment_probe(self, dataset) -> dict[str, float]:
        validation = dataset.get_validation_dataset()
        count = min(16, len(validation))
        device = self.model.device
        generator = torch.Generator(device=device).manual_seed(self.cfg.training.seed + 1042)
        positions = torch.linspace(0, len(validation) - 1, count).long().tolist()
        accum = torch.zeros(4, dtype=torch.float64)
        width = self.model.obs_encoder.image_feature_dim
        for start in range(0, count, 4):
            batch = torch.utils.data.default_collate([validation[i] for i in positions[start:start + 4]])
            batch = dict_apply(batch, lambda tensor: tensor.to(device))
            model = self.model
            projected, _, target = model.obs_encoder.alignment_features(model.normalizer.normalize(batch['obs']))
            actions = model.normalizer['action'].normalize(batch['action'])
            noise = torch.randn(actions.shape, generator=generator, device=device)
            steps = torch.randint(model.noise_scheduler.config.num_train_timesteps, (len(actions),),
                                  generator=generator, device=device)
            noisy = model.noise_scheduler.add_noise(actions, noise, steps)
            diff = model.model(noisy, steps, global_cond=projected) - model.model(noisy, steps, global_cond=target)
            frame_errors = (projected - target).reshape(len(actions), model.n_obs_steps, -1)
            blocks = frame_errors.split([width, width, 7], dim=-1)
            accum += torch.stack([v.square().mean() for v in (*blocks, diff)]).double().cpu() * len(actions)
        return dict(zip(('vision_mse', 'tactile_mse', 'state_mse', 'epsilon_mse'), (accum / count).tolist()))

    def _loader(self, dataset, training, start_batch=0):
        loader = super()._loader(dataset, training, start_batch)
        if training and start_batch == 0 and self.epoch in (0, 1):
            self.log('heldout_alignment', phase='before' if self.epoch == 0 else 'after',
                     **self.alignment_probe(dataset))
        return loader
