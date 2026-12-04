"""Ball Sorting Stage 2 with a 256-dimensional L1 sensor teacher."""
import copy
import torch
from torch import nn

from adavip.manifeel.ball_sensor_l1 import BallSensorEncoder
from adavip.manifeel.full_sensor_schema import IMAGE_KEYS
from adavip.manifeel.usb_uvip import USBUVIPPolicy, USBUVIPDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


class BallStage2Dataset(USBUVIPDataset):
    """Use the common complete-window label join and E300 normalization."""
    def __init__(self, normalizer_path, **kwargs):
        super().__init__(**kwargs)
        self.normalizer_path = normalizer_path
        self.manifest['normalization'] = 'fixed_l1_e300_ema'

    def get_normalizer(self):
        normalizer = LinearNormalizer()
        normalizer.load_state_dict(torch.load(self.normalizer_path, map_location='cpu', weights_only=True))
        return normalizer


class BallStage2Encoder(BallSensorEncoder):
    """Condition five image tokens with vision/tactile utility, retaining robot state."""
    def __init__(self, path_type, **kwargs):
        super().__init__(**kwargs)
        if path_type not in ('attention_fresh', 'direct_teacher'):
            raise ValueError(path_type)
        self.image_keys = IMAGE_KEYS
        self.condition_dim = d = self.token_dim
        self.direct = path_type == 'direct_teacher'
        self.utility_predictor = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))
        self.z_projection = nn.Sequential(nn.Linear(d, 64), nn.SiLU())
        self.utility_projection = nn.Sequential(nn.Linear(2, 64), nn.SiLU())
        self.hypernets = nn.ModuleList(nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2*d))
                                       for _ in range(2))
        for net in self.hypernets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        if not self.direct:
            self.query_projection = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(self.query_projection[-1].weight)
            nn.init.zeros_(self.query_projection[-1].bias)
            self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
            self.norm = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2*d), nn.SiLU(), nn.Linear(2*d, d))
            self.teacher_fusion = copy.deepcopy(self.fusion).requires_grad_(False)

    def heads(self, tokens, warmup=False, alignment=False):
        z = self.fuse_state_tokens(tokens)
        utility = self.utility_predictor(z if warmup else z.detach())
        query = z.detach() if alignment else z
        context = torch.cat((self.z_projection(query), self.utility_projection(utility.detach())), dim=-1)
        parts = []
        for net, group in zip(self.hypernets, (tokens[:, :3], tokens[:, 3:5])):
            scale, bias = net(context).unsqueeze(1).chunk(2, dim=-1)
            parts.append(group * (1 + scale) + bias)
        modulated = torch.cat((*parts, tokens[:, 5:]), dim=1)
        if self.direct:
            return self.fuse_state_tokens(modulated), utility
        query = query + self.query_projection(utility.detach())
        result, _ = self.attention(query[:, None], modulated, modulated, need_weights=False)
        result = self.norm(result[:, 0])
        return self.norm(result + self.ff(result)), utility

    def encode_with_utility(self, observations, *, train_fusion_from_utility=False):
        return self.heads(self.encode_sensor_tokens(observations), warmup=train_fusion_from_utility)

    def forward(self, observations, presence=None):
        if presence is not None and not bool(presence.all()):
            raise ValueError('Stage 2 uses full inputs')
        return self.encode_with_utility(observations)[0]


class BallStage2Policy(USBUVIPPolicy):
    """Keep original Stage 2 loss; align only the attention output during warmup."""
    def configure_epoch(self, epoch, warmup_epochs):
        super().configure_epoch(epoch, warmup_epochs)
        enc = self.obs_encoder
        if not enc.direct:
            enc.teacher_fusion.requires_grad_(False)
            if self.utility_only:
                for layer in (enc.query_projection, enc.attention, enc.norm, enc.ff):
                    layer.requires_grad_(True)

    def losses(self, batch, condition_ids, noise=None, timesteps=None):
        enc = self.obs_encoder
        if not self.utility_only or enc.direct:
            return super().losses(batch, condition_ids, noise, timesteps)
        if bool(condition_ids.any()):
            raise ValueError('Stage 2 uses full inputs')
        with torch.no_grad():
            tokens = enc.encode_sensor_tokens(self.normalizer.normalize(batch['obs']))
            target = enc.teacher_fusion(torch.cat((tokens.flatten(1), tokens.new_ones((len(tokens), 6))), -1))
        condition, utility = enc.heads(tokens, warmup=True, alignment=True)
        util = nn.functional.smooth_l1_loss(utility, batch['utility'].to(utility) / self.utility_rms,
                                           reduction='none').mean(-1)
        align = (condition - target).square().mean(-1)
        self.last_metrics = dict(action_loss=0., utility_loss=float(util.detach().mean()),
                                 alignment_loss=float(align.detach().mean()), utility_only=False)
        return util + align
