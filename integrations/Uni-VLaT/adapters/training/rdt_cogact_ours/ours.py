"""Shared latent prediction heads with GR00T tactile encoding.

Only causal observations are accepted by context(). Future observations enter
targets() exclusively and are stop-gradient. All targets are absolute.
"""
from copy import deepcopy

import torch
from torch import nn

from .vendor.tactile_encoder import (
    TactileEncoder, TactileTemporalEncoder, TactileDreamHead,
    touch_dreaming_loss, ema_update,
)
from .vendor.embodiment_conditioned_mlp import SmallMLP


class OursBranches(nn.Module):
    def __init__(self, contract, trunk_dim, vision_dim, tactile_dim=1536, state_dim=1024, hidden_dim=512):
        super().__init__()
        assert contract['prediction_targets'] == dict(tactile='absolute',state='absolute',vision='absolute')
        assert contract['tactile_history_offsets'] == [-3,-2,-1,0]
        assert contract['future_offsets'] == [1,2,3,4]
        assert contract['predictor_source'] == 'post_dit_tactile_tokens'
        assert contract['physical_hands_installed'] is False
        self.contract = deepcopy(contract)
        c = contract['tactile_preprocessing']
        self.tactile = TactileEncoder(
            raw_dim=768, valid_idx=c['tactile_valid_idx'], region_sizes=c['tactile_region_sizes'],
            embed_dim=tactile_dim, num_tokens=8, hidden_dim=hidden_dim,
            deadband=c['tactile_deadband'], region_scales=c['tactile_region_scales'],
            region_mask=c['tactile_region_mask'], representation=c['tactile_representation'],
            circular_axis=c['tactile_circular_axis'], axial_top_k=c['tactile_axial_top_k'],
            axial_shift_max=c['tactile_axial_shift_max'], device_dropout_prob=c['tactile_device_dropout_prob'],
            axial_encoder_type=c['tactile_axial_encoder_type'])
        self.temporal = TactileTemporalEncoder(tactile_dim, hidden_dim, 4, 1, 8)
        self.state = SmallMLP(46, hidden_dim, state_dim)
        self.tactile_to_trunk = nn.Linear(tactile_dim, trunk_dim)
        self.state_to_trunk = nn.Linear(state_dim, trunk_dim)
        self.input_gate = nn.Parameter(torch.tensor(.1))
        self.teacher_tactile = deepcopy(self.tactile).requires_grad_(False).eval()
        self.teacher_state = deepcopy(self.state).requires_grad_(False).eval()
        self.predictors = nn.ModuleDict({
            'tactile': TactileDreamHead(trunk_dim,tactile_dim,4,hidden_dim),
            'state': TactileDreamHead(trunk_dim,state_dim,4,hidden_dim),
            'vision': TactileDreamHead(trunk_dim,vision_dim,4,hidden_dim),
        })

    def train(self, mode=True):
        super().train(mode)
        self.teacher_tactile.eval(); self.teacher_state.eval()
        return self

    def context(self, tactile_history, state_current):
        assert tactile_history.ndim == 3 and tactile_history.shape[1:] == (4,768)
        assert state_current.shape == (len(tactile_history),46)
        b = len(tactile_history)
        slots = self.tactile(tactile_history.reshape(b*4,768)).reshape(b,4,8,-1)
        tactile = self.temporal(slots)
        return self.input_gate * self.tactile_to_trunk(tactile), self.state_to_trunk(self.state(state_current))[:,None]

    @torch.no_grad()
    def targets(self, tactile_future, state_future, vision_future):
        assert tactile_future.shape[1:] == (4,768)
        assert state_future.shape[1:] == (4,46)
        assert vision_future.ndim == 3 and vision_future.shape[1] == 4
        return dict(tactile=self.teacher_tactile.encode_pooled(tactile_future),
                    state=self.teacher_state(state_future), vision=vision_future.detach())

    def losses(self, post_dit_tactile, targets):
        assert post_dit_tactile.shape[1] == 8
        context = post_dit_tactile.mean(dim=1)
        losses = {k: touch_dreaming_loss(head(context), targets[k].detach(), beta=1.) for k,head in self.predictors.items()}
        total = sum(self.contract['lambda_'+k] * v for k,v in losses.items())
        return total, losses

    @torch.no_grad()
    def update_teachers(self):
        decay = self.contract['ema_decay']
        ema_update(self.teacher_tactile,self.tactile,decay)
        ema_update(self.teacher_state,self.state,decay)
