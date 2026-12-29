"""Sharpa training architecture with OpenPI-style 10-step Euler sampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GemmaConfig, PaliGemmaConfig
from transformers.models.gemma.modeling_gemma import (
    GemmaAttention,
    GemmaMLP,
    GemmaRMSNorm,
    apply_rotary_pos_emb,
)
from transformers.models.siglip.modeling_siglip import SiglipVisionModel


class AdaNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(1024, 3072)

    def forward(self, x, time):
        scale, bias, gate = self.dense(time)[:, None].chunk(3, dim=-1)
        y = F.rms_norm(x.float(), (1024,), eps=1e-6)
        return (y * (1 + scale.float()) + bias.float()).to(x.dtype), gate


class Stream(nn.Module):
    def __init__(self, cfg, i, adaptive=False):
        super().__init__()
        self.self_attn = GemmaAttention(cfg, i)
        self.mlp = GemmaMLP(cfg)
        self.input_layernorm = AdaNorm() if adaptive else GemmaRMSNorm(cfg.hidden_size)
        self.post_attention_layernorm = (
            AdaNorm() if adaptive else GemmaRMSNorm(cfg.hidden_size)
        )

    def project(self, x):
        def heads(layer):
            return layer(x).view(*x.shape[:2], -1, 256).transpose(1, 2)

        att = self.self_attn
        return heads(att.q_proj), heads(att.k_proj), heads(att.v_proj)


class JointLayer(nn.Module):
    def __init__(self, text, action, i):
        super().__init__()
        self.prefix = Stream(text, i)
        self.suffix = Stream(action, i, True)

    @staticmethod
    def attend(q, k, v):
        y = F.scaled_dot_product_attention(
            q, k.expand(-1, q.size(1), -1, -1), v.expand(-1, q.size(1), -1, -1)
        )
        return y.transpose(1, 2).reshape(q.size(0), -1, 2048)

    def prefill(self, p, cos, sin):
        q, k, v = self.prefix.project(self.prefix.input_layernorm(p))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        p = p + self.prefix.self_attn.o_proj(self.attend(q, k, v))
        p = p + self.prefix.mlp(self.prefix.post_attention_layernorm(p))
        return p, (k, v)

    def denoise(self, a, t, cos, sin, cache):
        ap, gate = self.suffix.input_layernorm(a, t)
        q, k, v = self.suffix.project(ap)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = torch.cat([cache[0], k], dim=2)
        v = torch.cat([cache[1], v], dim=2)
        a = a + gate * self.suffix.self_attn.o_proj(self.attend(q, k, v))
        ap, gate = self.suffix.post_attention_layernorm(a, t)
        return a + gate * self.suffix.mlp(ap)


class Pi05(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = PaliGemmaConfig()
        vis = cfg.vision_config
        vis.intermediate_size = 4304
        vis._attn_implementation = "sdpa"
        self.vision_tower = SiglipVisionModel(vis)
        self.projector = nn.Linear(1152, 2048)
        self.tokens = nn.Embedding(257152, 2048)

        def gemma(width, ff):
            return GemmaConfig(
                hidden_size=width,
                intermediate_size=ff,
                num_hidden_layers=18,
                num_attention_heads=8,
                num_key_value_heads=1,
                head_dim=256,
                hidden_activation="gelu_pytorch_tanh",
            )

        self.layers = nn.ModuleList(
            [JointLayer(gemma(2048, 16384), gemma(1024, 4096), i) for i in range(18)]
        )
        self.norm = AdaNorm()
        self.time_mlp_in = nn.Linear(1024, 1024)
        self.time_mlp_out = nn.Linear(1024, 1024)
        self.action_in_proj = nn.Linear(32, 1024)
        self.action_out_proj = nn.Linear(1024, 32)

    def sample(self, images, ids):
        # Single unpadded example. Prefix tokens cannot attend to the action suffix.
        dtype = self.projector.weight.dtype
        device = ids.device
        img = images.permute(0, 3, 1, 2).to(dtype) / 127.5 - 1
        feat = self.vision_tower(pixel_values=img).last_hidden_state
        visual = self.projector(feat).reshape(1, -1, 2048)
        initial = torch.cat([visual, self.tokens(ids) * math.sqrt(2048)], 1)
        length = initial.size(1) + 16
        pos = torch.arange(length, device=device)
        phase = pos[None, :, None].float() * torch.pow(
            10000.0, -torch.arange(128, device=device) / 128
        )
        phase = phase.repeat(1, 1, 2)
        cos, sin = phase.cos().to(dtype), phase.sin().to(dtype)
        cache = []
        prefix = initial
        for layer in self.layers:
            prefix, kv = layer.prefill(prefix, cos[:, :-16], sin[:, :-16])
            cache.append(kv)
        freq = (2 * math.pi / 0.004) * torch.pow(
            1000.0, -torch.linspace(0, 1, 512, device=device)
        )
        x = torch.randn(1, 16, 32, device=device)
        for step in range(10):
            phi = (1 - step / 10) * freq[None]
            time = torch.cat([phi.sin(), phi.cos()], 1).to(dtype)
            time = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time))))
            a = self.action_in_proj(x.to(dtype))
            for layer, kv in zip(self.layers, cache, strict=True):
                a = layer.denoise(a, time, cos[:, -16:], sin[:, -16:], kv)
            x = x - self.action_out_proj(self.norm(a, time)[0]).float() / 10
        return x[0, :, :29]
