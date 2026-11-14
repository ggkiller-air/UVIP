"""Small UVIP modules; no teacher, future observations or action inputs at inference."""
from __future__ import annotations

import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    """Zero-output residual on an inherited action-expert projection."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False,
                              device=base.weight.device, dtype=base.weight.dtype)
        self.up = nn.Linear(rank, base.out_features, bias=False,
                            device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def add_action_lora(module: nn.Module, rank: int) -> int:
    """Adapt only native attention projections, leaving FFNs and encoders intact."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in {"to_q", "to_k", "to_v"}:
            setattr(module, name, LoRALinear(child, rank))
            count += 1
        elif not isinstance(child, LoRALinear):
            count += add_action_lora(child, rank)
    return count


class UtilityModulation(nn.Module):
    """Context -> detached utility -> identity-initialized V/T FiLM.

    T is the native joint tactile slot block (vest and arms are fused by the
    inherited encoder). Whole-vision utility is an independent intervention;
    no redundant second whole-tactile label is added for the single T block.
    """

    def __init__(self, vision_width: int, action_width: int, tactile: bool,
                 context_dim: int = 256):
        super().__init__()
        self.groups = ("V1", "V2", "P", "L") + (("T",) if tactile else ())
        self.utility_names = self.groups + ("vision",)
        self.sensors = ("V1", "V2") + (("T",) if tactile else ())
        widths = {k: vision_width if k in {"V1", "V2", "L"} else action_width
                  for k in self.groups}
        self.projections = nn.ModuleDict({k: nn.Sequential(
            nn.Linear(v, context_dim), nn.LayerNorm(context_dim), nn.SiLU())
            for k, v in widths.items()})
        self.context = nn.Sequential(nn.Linear(len(widths) * context_dim, context_dim),
                                     nn.SiLU(), nn.Linear(context_dim, context_dim))
        self.predictor = nn.Sequential(nn.Linear(context_dim, context_dim), nn.SiLU(),
                                       nn.Linear(context_dim, len(self.utility_names)))
        self.context_condition = nn.Sequential(nn.Linear(context_dim, 64), nn.SiLU())
        self.utility_condition = nn.Sequential(nn.Linear(len(self.utility_names), 64), nn.SiLU())
        self.film = nn.ModuleDict({k: nn.Linear(128, 2 * widths[k]) for k in self.sensors})
        for layer in self.film.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("utility_rms", torch.ones(len(self.utility_names)))

    def forward(self, tokens, masks):
        pooled = []
        for name in self.groups:
            valid = masks[name]
            value = tokens[name].masked_fill(~valid[..., None], 0)
            mean = value.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
            pooled.append(self.projections[name](mean))
        context = self.context(torch.cat(pooled, -1))
        utility = self.predictor(context.detach())
        condition = torch.cat((self.context_condition(context),
                               self.utility_condition(utility.detach())), -1)
        parameters = {k: layer(condition).chunk(2, -1) for k, layer in self.film.items()}
        return utility, parameters


def film(value, parameters):
    gamma, beta = parameters
    return value * (1 + gamma[:, None]) + beta[:, None]


def vision_masks(input_ids, attention_mask, image_token_id):
    """Exactly two current-view blocks, in the processor's camera order."""
    image = input_ids == image_token_id
    starts = image & ~torch.nn.functional.pad(image[:, :-1], (1, 0), value=False)
    blocks = starts.long().cumsum(1)
    if not torch.all(starts.sum(1) == 2):
        raise ValueError("G1 UVIP expects exactly two current camera blocks, no future images")
    return {"V1": image & (blocks == 1), "V2": image & (blocks == 2),
            "L": ~image & attention_mask.bool()}
