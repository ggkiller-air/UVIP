"""USB-only A--F UVIP ablations with ResNet-only teacher initialization."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adavip.manifeel.single_task_teacher import SingleTaskTeacherEncoder, SingleTaskTeacherPolicy
from adavip.manifeel.usb_dropout import USBUpstreamDataset, USBDropoutWorkspace
from adavip.manifeel.usb_utility_labels import complete_index


class USBUVIPEncoder(SingleTaskTeacherEncoder):
    """Three history tokens, optionally FiLM-modulated, fused by attention or MLP."""

    def __init__(self, variant: str, direct_condition: bool = False, **kwargs):
        if variant not in 'ABCDEF' or len(variant) != 1:
            raise ValueError('Unknown USB ablation')
        super().__init__(**kwargs)
        self.variant = variant
        self.direct_condition = direct_condition
        d = self.token_dim
        film_width = d
        if direct_condition:
            if variant != 'A' or len(self.image_keys) != 2 or self.image_keys[0] != 'front':
                raise ValueError('Direct conditioning requires the front-camera full UVIP architecture')
            film_width = self.image_feature_dim
            self.condition_dim = self.n_obs_steps * (2 * film_width + 7)
        # Construct common heads before pruning to preserve common initialization.
        self.utility_predictor = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))
        self.z_projection = nn.Sequential(nn.Linear(d, 64), nn.SiLU())
        self.utility_projection = nn.Sequential(nn.Linear(2, 64), nn.SiLU())
        self.hypernets = nn.ModuleList([nn.Sequential(nn.Linear(128, 128), nn.SiLU(),
                                                    nn.Linear(128, 2*film_width)) for _ in range(2)])
        for net in self.hypernets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        self.query_projection = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.query_projection[-1].weight)
        nn.init.zeros_(self.query_projection[-1].bias)
        self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2*d), nn.SiLU(), nn.Linear(2*d, d))
        self.final_mlp = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, d))
        self.missing_tokens = None  # Stage2 trains with full inputs only.
        if variant in 'BDE':
            self.utility_predictor = self.utility_projection = self.query_projection = None
        if variant in 'CD':
            self.hypernets = self.z_projection = self.utility_projection = None
        if variant in 'EF' or direct_condition:
            self.attention = self.norm = self.ff = self.query_projection = None
        if variant not in 'EF':
            self.final_mlp = None
        if variant in 'BE':
            for net in self.hypernets:
                net[0].weight = nn.Parameter(net[0].weight[:, :64].detach().clone())
                net[0].in_features = 64
        # D does not need a utility/context branch beyond its ordinary attention query.

    def encode_with_utility(self, observations, *, train_fusion_from_utility=False):
        """Detach utility supervision inputs and action conditioning separately."""
        histories = self.image_histories(observations)
        return self.fuse_histories(histories, observations['state'], train_fusion_from_utility)

    def fuse_histories(self, histories, state, train_fusion_from_utility=False, detach_action_context=False):
        """Fuse shared per-frame features with independent utility and action gradient routing."""
        tokens = self.history_tokens(histories, state)
        flags = tokens.new_ones((len(tokens), 2))
        z = self.fusion(torch.cat((tokens.flatten(1), flags), -1))
        predictor_input = z if train_fusion_from_utility else z.detach()
        utility = self.utility_predictor(predictor_input) if self.utility_predictor is not None else None
        if detach_action_context:
            z = z.detach()
        if self.hypernets is not None:
            context = self.z_projection(z)
            if self.utility_projection is not None:
                context = torch.cat((context, self.utility_projection(utility.detach())), -1)
            modulated = []
            for i, net in enumerate(self.hypernets):
                gamma, beta = net(context).chunk(2, -1)
                if self.direct_condition:
                    feature = histories[self.image_keys[i]]
                    modulated.append(feature * (1 + gamma[:, None]) + beta[:, None])
                else:
                    modulated.append(tokens[:, i] * (1 + gamma) + beta)
            if self.direct_condition:
                return torch.cat((*modulated, state), -1).flatten(1), utility
            tokens = torch.stack((*modulated, tokens[:, 2]), 1)
        if self.attention is None:
            condition = self.final_mlp(tokens.flatten(1))
        else:
            query = z if self.query_projection is None else z + self.query_projection(utility.detach())
            attended, _ = self.attention(query[:, None], tokens, tokens, need_weights=False)
            fused = self.norm(attended[:, 0])
            condition = self.norm(fused + self.ff(fused))
        return condition, utility

    def forward(self, observations, presence):
        """Support the inherited native action sampler with complete observations."""
        if not bool(presence.all()):
            raise ValueError('USB UVIP expects complete inputs')
        return self.encode_with_utility(observations)[0]


class USBUVIPPolicy(SingleTaskTeacherPolicy):
    """Fresh DDPM action model; utility loss trains only the detached predictor."""

    def __init__(self, utility_rms=(1., 1.), utility_weight=.05, warmup_fusion=False, **kwargs):
        super().__init__(**kwargs)
        rms = torch.as_tensor(utility_rms, dtype=torch.float32)
        if rms.shape != (2,) or not torch.isfinite(rms).all() or (rms <= 0).any():
            raise ValueError('Need two positive training-only utility RMS values')
        self.register_buffer('utility_rms', rms)
        self.utility_weight = utility_weight
        self.warmup_fusion = warmup_fusion
        self.utility_only = False
        self.last_metrics = {}

    def configure_epoch(self, epoch, warmup_epochs):
        """Warm up the utility predictor and optionally its upstream fusion MLP."""
        self.utility_only = self.obs_encoder.utility_predictor is not None and epoch < warmup_epochs
        self.requires_grad_(not self.utility_only)
        self._dummy_variable.requires_grad_(False)
        self.normalizer.requires_grad_(False)
        if self.obs_encoder.utility_predictor is not None:
            self.obs_encoder.utility_predictor.requires_grad_(True)
        if self.utility_only and self.warmup_fusion:
            self.obs_encoder.fusion.requires_grad_(True)

    def initialize_resnets(self, teacher_state):
        """Strictly copy only independent EMA ResNet tensors from the native teacher."""
        copied = []
        for key, backbone in self.obs_encoder.image_encoders.items():
            prefix = f'obs_encoder.key_model_map.{key}.'
            state = {name[len(prefix):]: value for name, value in teacher_state.items() if name.startswith(prefix)}
            backbone.load_state_dict(state, strict=True)
            copied.extend(prefix+name for name in state)
        return copied

    def losses(self, batch, condition_ids, noise=None, timesteps=None):
        """Use signed utility targets in vision/tactile order and native epsilon MSE."""
        if bool(condition_ids.any()):
            raise ValueError('No Stage2 input dropout')
        condition, utility = self.obs_encoder.encode_with_utility(
            self.normalizer.normalize(batch['obs']), train_fusion_from_utility=self.utility_only and self.warmup_fusion)
        utility_loss = condition.new_zeros(len(condition))
        if utility is not None:
            target = batch['utility'].to(utility) / self.utility_rms
            utility_loss = nn.functional.smooth_l1_loss(utility, target, reduction='none').mean(-1)
        if self.utility_only:
            action_loss = utility_loss.detach().new_zeros(utility_loss.shape)
            total = utility_loss
        else:
            action = self.normalizer['action'].normalize(batch['action'])
            noise = torch.randn_like(action) if noise is None else noise
            timesteps = torch.randint(self.noise_scheduler.config.num_train_timesteps,
                                      (len(action),), device=action.device) if timesteps is None else timesteps
            prediction = self.model(self.noise_scheduler.add_noise(action, noise, timesteps), timesteps,
                                    global_cond=condition)
            action_loss = (prediction-noise).square().mean((1, 2))
            total = action_loss + self.utility_weight*utility_loss
        self.last_metrics = {'action_loss': float(action_loss.detach().mean()),
                             'utility_loss': float(utility_loss.detach().mean()), 'utility_only': self.utility_only}
        return total


class USBUVIPDataset:
    """Join verified K64 labels to native windows, never using heldout labels in training."""

    def __init__(self, labels: str, **kwargs):
        self.native = USBUpstreamDataset(**kwargs)
        expected = complete_index((self.native, self.native.get_validation_dataset()))
        self.rows = np.flatnonzero(expected['split'] == 0)
        if labels is None:
            self.index = expected
            self.utility = None
            self.manifest = {**self.native.manifest, 'window_protocol': 'complete_windows_only'}
            return
        directory = Path(labels)
        receipt = json.loads((directory/'COMPLETE.json').read_text())
        for name in ('window_index.npy', 'utility.npy'):
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != receipt['files'][name]:
                raise ValueError('Label checksum mismatch')
        self.index = np.load(directory/'window_index.npy')
        self.utility = np.load(directory/'utility.npy')
        np.testing.assert_array_equal(self.index, expected)
        if self.utility.shape != (len(self.index), 2) or not np.isfinite(self.utility).all():
            raise ValueError('Invalid utility labels')
        self.manifest = {**self.native.manifest, 'label_contract': receipt['contract'],
                         'label_directory': str(directory.resolve()), 'label_files': receipt['files'],
                         'window_protocol': 'complete_windows_only', 'utility_order': ['vision', 'tactile']}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        row = self.rows[position]
        result = self.native[int(self.index[row]['dataset_index'])]
        if self.utility is not None:
            result['utility'] = torch.as_tensor(self.utility[row].copy(), dtype=torch.float32)
        return result

    def get_normalizer(self):
        return self.native.get_normalizer()

    def load_to_ram(self, workers=3):
        self.native.load_to_ram(workers)

    def get_validation_dataset(self):
        result = copy.copy(self)
        result.native = self.native.get_validation_dataset()
        result.rows = np.flatnonzero(self.index['split'] == 1)
        return result


class USBUVIPWorkspace(USBDropoutWorkspace):
    """Reuse atomic resume/RNG/checkpoint retention and configure epoch-wise warmup."""

    def _loader(self, dataset, training, start_batch=0):
        if training:
            self.model.configure_epoch(self.epoch, self.cfg.uvip.utility_warmup_epochs)
        return super()._loader(dataset, training, start_batch)

    def _log_first_gradients(self):
        norms = {name: float(p.grad.norm()) for name, p in self.model.named_parameters() if p.grad is not None}
        self.log('first_gradient_check', utility_only=self.model.utility_only, gradient_norms=norms)

    def log(self, event, **values):
        if event == 'train_step':
            values.update(self.model.last_metrics)
        super().log(event, **values)
