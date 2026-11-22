"""Native SimpleTouch caches/flow objectives with observation-only UVIP."""

from dataclasses import replace

import torch

from .native_imports import initialize
initialize()

from rlinf.models.embodiment.openpi_pytorch.pi0_model import model as native_model
from rlinf.models.embodiment.openpi_pytorch.pi0_model.pi0 import Pi0

from .modulation import GROUPS, LoRAFeedForward, LoRALinear, UtilityModulation


class SimpleTouchUVIP(Pi0):
    """Preserve the complete teacher; adapt V/T tokens and action expert only."""

    def attach_uvip(self, rank=16):
        self.requires_grad_(False)
        self.uvip = UtilityModulation().to(next(self.parameters()).device)
        if len(self.llm.layers) != 18:
            raise ValueError("Expected the released 18-layer SimpleTouch teacher")
        for layer in self.llm.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                projections = getattr(layer.attn, name)
                projections[1] = LoRALinear(projections[1], rank)
            layer.mlps[1] = LoRAFeedForward(layer.mlps[1], rank)
        self.uvip_enabled = True
        self._prefix_override = None
        self._touch_override = None
        self.last_utility = None
        self.set_phase("warmup")
        return self

    def set_phase(self, phase):
        if phase not in ("warmup", "stage2"):
            raise ValueError(phase)
        for name, parameter in self.named_parameters():
            predictor = name.startswith("uvip.utility_predictor.")
            adapter = name.startswith("uvip.") or ".lora_a" in name or ".lora_b" in name
            parameter.requires_grad_(predictor or (phase == "stage2" and adapter))
        self.eval()

    @torch.no_grad()
    def encode_observation(self, observation, state_token_mask, language_token_mask):
        """Cache frozen pre-fusion features only; preserve all T3 spatial tokens."""
        observation = native_model.preprocess_observation(observation, train=False)
        observation = native_model._observation_to_dtype(observation, self.embed_dtype)
        prefix = super().embed_prefix(observation)
        current = super().encode_policy_tactile(observation)
        touch = super()._embed_tactile_expert_tokens(current)
        text_length = observation.tokenized_prompt.shape[1]
        patches, remainder = divmod(prefix[0].shape[1] - text_length, 3)
        if remainder or touch.shape[1:] != (394, 1024):
            raise ValueError("Unexpected released token layout")
        return observation, prefix, touch, current, patches, state_token_mask, language_token_mask

    def prepare(self, features, presence=None):
        """Apply input ablations before expert fusion, and optional identity FiLM."""
        obs, prefix, touch, current, patches, state_tokens, language_tokens = features
        batch, device = touch.shape[0], touch.device
        if presence is None:
            presence = torch.ones(batch, 6, dtype=torch.bool, device=device)
        presence = presence.to(device=device, dtype=torch.bool)
        prefix_tokens, prefix_mask, ar_mask = prefix
        prefix_mask = prefix_mask.clone()
        prefix_mask[:, :patches] &= presence[:, 0, None]
        prefix_mask[:, patches:2*patches] &= presence[:, 1, None]
        text_mask = prefix_mask[:, 3*patches:]
        text_mask &= ~(state_tokens & ~presence[:, 4, None])
        text_mask &= ~(language_tokens & ~presence[:, 5, None])
        text = prefix_tokens[:, 3*patches:]
        tactile_masks = {key: obs.tactile_masks[key] & presence[:, 2+i]
                         for i, key in enumerate(("left_gsmini_rgb", "right_gsmini_rgb"))}
        obs = replace(obs, state=obs.state * presence[:, 4, None],
                      tokenized_prompt_mask=text_mask, tactile_masks=tactile_masks)
        masks = {
            "V1": prefix_mask[:, :patches], "V2": prefix_mask[:, patches:2*patches],
            "T1": tactile_masks["left_gsmini_rgb"][:, None].expand(-1, 197),
            "T2": tactile_masks["right_gsmini_rgb"][:, None].expand(-1, 197),
            "P": state_tokens & text_mask, "L": language_tokens & text_mask,
        }
        tokens = {"V1": prefix_tokens[:, :patches], "V2": prefix_tokens[:, patches:2*patches],
                  "T1": touch[:, :197], "T2": touch[:, 197:], "P": text, "L": text}
        if self.uvip_enabled:
            tokens, self.last_utility = self.uvip(tokens, masks)
        else:
            self.last_utility = None
        self._prefix_override = (torch.cat([
            tokens["V1"], tokens["V2"], prefix_tokens[:, 2*patches:]
        ], 1), prefix_mask, ar_mask)
        self._touch_override = torch.cat([tokens["T1"], tokens["T2"]], 1)
        return obs, current

    def embed_prefix(self, observation):
        if self._prefix_override is None:
            return super().embed_prefix(observation)
        return self._prefix_override

    def _embed_tactile_expert_tokens(self, tactile_latents):
        if self._touch_override is None:
            return super()._embed_tactile_expert_tokens(tactile_latents)
        return self._touch_override

    def context_cache(self, features, presence=None):
        obs, current = self.prepare(features, presence)
        _, mask, cache = self.build_prefix_cache(obs)
        mask, cache = self.build_tactile_expert_cache(obs, current, mask, cache)
        return obs, mask, cache

    def action_loss(self, context, actions, noise, time):
        """Match native reduction, including all 32 padded action dimensions."""
        obs, mask, cache = context
        actions, noise, time = [x.to(self.embed_dtype) for x in (actions, noise, time)]
        xt = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        hidden = self.run_suffix(obs, xt, time, cache, mask)
        velocity = self.action_out_proj(hidden[:, -self.action_horizon:])
        # Native compute_loss first averages channels, then timesteps.
        return (velocity - (noise - actions)).square().mean(-1).mean(-1)

    def future_loss(self, context, future, noise=None, time=None):
        """Native multi-horizon auxiliary loss; targets never enter action queries."""
        obs, mask, cache = context
        future = self.normalize_tactile_expert_future(future.to(self.embed_dtype))
        if noise is None:
            noise = torch.randn_like(future)
        else:
            noise = noise.to(future.dtype)
        if time is None:
            time = sample_time(len(future), future.device, future.dtype)
        else:
            time = time.to(future.dtype)
        expanded = time.reshape(len(time), *([1] * (future.ndim - 1)))
        noisy = expanded * noise + (1 - expanded) * future
        velocity, _ = self.run_tactile_future_suffix(obs, noisy, time, cache, mask)
        loss_mask = self._tactile_expert_token_mask(
            obs, future=True, device=future.device, batch_size=len(future), purpose="loss")
        return self._multi_horizon_tactile_flow_loss(velocity, noise-future, loss_mask)

    def sample_prepared(self, features, noise, num_steps=10):
        """Native Fast Euler path, using a UVIP cache once per policy query."""
        obs, _ = self.prepare(features)
        return super().sample_actions(obs, noise=noise, num_steps=num_steps)

    def sample_actions(self, observation, *, num_steps=10, noise=None, rng=None, **kwargs):
        """Native deployment entry point: apply UVIP before building reusable KV."""
        from .data import prompt_spans
        import numpy as np
        if not hasattr(self, "span_tokenizer"):
            raise RuntimeError("Deployment requires the teacher tokenizer/task prompt")
        spans = [prompt_spans(self.span_tokenizer, self.span_prompt,
                              state[:8].float().cpu().numpy(), tokens.cpu().numpy())
                 for state, tokens in zip(observation.state, observation.tokenized_prompt)]
        device = observation.state.device
        p_mask = torch.as_tensor(np.stack([x[0] for x in spans]), device=device)
        l_mask = torch.as_tensor(np.stack([x[1] for x in spans]), device=device)
        features = self.encode_observation(observation, p_mask, l_mask)
        obs, _ = self.prepare(features)
        return super().sample_actions(obs, num_steps=num_steps, noise=noise, rng=rng, **kwargs)


def sample_time(batch, device, dtype):
    value = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.)).sample((batch,))
    return (value.to(device=device, dtype=dtype) * .999 + .001)
