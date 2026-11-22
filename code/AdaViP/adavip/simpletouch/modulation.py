"""Observation-only modulation with intact native spatial token sequences."""

import math

import torch
from torch import nn

GROUPS = ("V1", "V2", "T1", "T2", "P", "L")
WIDTHS = (2048, 2048, 1024, 1024, 2048, 2048)
UTILITY_NAMES = (*GROUPS, "vision", "tactile")


class UtilityModulation(nn.Module):
    """Pool a side branch, predict signed utilities, FiLM native V/T tokens."""

    def __init__(self, context_dim=256):
        super().__init__()
        self.projections = nn.ModuleDict({n: nn.Sequential(
            nn.Linear(w, context_dim), nn.LayerNorm(context_dim), nn.SiLU()
        ) for n, w in zip(GROUPS, WIDTHS)})
        self.context = nn.Sequential(nn.Linear(6 * context_dim + 6, context_dim),
                                     nn.SiLU(), nn.Linear(context_dim, context_dim))
        self.utility_predictor = nn.Sequential(nn.Linear(context_dim, context_dim),
                                               nn.SiLU(), nn.Linear(context_dim, 8))
        self.context_condition = nn.Sequential(nn.Linear(context_dim, 64), nn.SiLU())
        self.utility_condition = nn.Sequential(nn.Linear(8, 64), nn.SiLU())
        self.film = nn.ModuleDict({n: nn.Linear(128, 2 * w)
                                  for n, w in zip(GROUPS[:4], WIDTHS[:4])})
        for layer in self.film.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens, masks):
        pooled, present = [], []
        for name, width in zip(GROUPS, WIDTHS):
            value, mask = tokens[name].float(), masks[name]
            if value.shape[-1] != width or mask.shape != value.shape[:2]:
                raise ValueError(f"Invalid {name} token/mask layout")
            valid = mask.any(1)
            mean = value.masked_fill(~mask[..., None], 0).sum(1)
            mean = mean / mask.sum(1, keepdim=True).clamp_min(1)
            pooled.append(self.projections[name](mean) * valid[:, None])
            present.append(valid)
        flags = torch.stack(present, -1).float()
        context = self.context(torch.cat([*pooled, flags], -1))
        utility = self.utility_predictor(context.detach())
        condition = torch.cat([self.context_condition(context),
                               self.utility_condition(utility.detach())], -1)
        result = dict(tokens)
        for name in GROUPS[:4]:
            gamma, beta = self.film[name](condition).chunk(2, -1)
            # Keep the original dtype and exact identity at zero initialization.
            value = tokens[name]
            result[name] = ((1 + gamma[:, None]) * value.float() + beta[:, None]).to(value.dtype)
            result[name] = result[name].masked_fill(~masks[name][..., None], 0)
        return result, utility


class LoRALinear(nn.Module):
    """Zero-output LoRA, with frozen native linear and FP32 adapter weights."""

    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, value):
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(value.float(), self.lora_a), self.lora_b)
        return self.base(value) + delta.to(value.dtype)


class LoRAFeedForward(nn.Module):
    """Three LoRA projections around Gemma's native packed gating matrices."""

    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        d, h = base.features, base.hidden_dim
        device = base.w_gating.device
        self.lora_a = nn.ParameterList([nn.Parameter(torch.empty(rank, size, device=device))
                                       for size in (d, d, h)])
        self.lora_b = nn.ParameterList([nn.Parameter(torch.zeros(size, rank, device=device))
                                       for size in (h, h, d)])
        for value in self.lora_a:
            nn.init.kaiming_uniform_(value, a=math.sqrt(5))

    def delta(self, value, index):
        return torch.nn.functional.linear(torch.nn.functional.linear(
            value.float(), self.lora_a[index]), self.lora_b[index]).to(value.dtype)

    def forward(self, value):
        from rlinf.models.embodiment.openpi_pytorch.pi0_model.gemma import gelu_glu
        gate = value @ self.base.w_gating[0].to(value.dtype) + self.delta(value, 0)
        up = value @ self.base.w_gating[1].to(value.dtype) + self.delta(value, 1)
        hidden = gelu_glu(gate, up)
        return hidden @ self.base.w_linear.to(value.dtype) + self.delta(hidden, 2)
