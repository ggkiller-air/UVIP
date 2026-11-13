"""Same-observation, paired-noise L1 counterfactual inference and route audits.

These interventions measure sensitivity of a fixed trained policy. They do not
measure realized motion, improvement, or the causal effect of a sensor on success.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from adavip.manifeel.l1_analysis_probe import attention_probabilities


MODES = ("full", "utility_mean", "utility_film_mean", "utility_query_mean",
         "film_mean", "film_off", "utility_swap")


def region_donor_indices(near, ever_success):
    """Cycle donors within pre-success geometric regions; singleton stays itself."""
    near, ever_success = np.asarray(near, dtype=bool), np.asarray(ever_success, dtype=bool)
    if near.ndim != 1 or near.shape != ever_success.shape:
        raise ValueError("Need matching one-dimensional near/success arrays")
    donor = np.arange(len(near))
    eligible = np.zeros(len(near), dtype=bool)
    for region in (False, True):
        indices = np.flatnonzero((near == region) & ~ever_success)
        if len(indices) >= 2:
            donor[indices] = np.roll(indices, -1)
            eligible[indices] = True
    return donor, eligible


class CounterfactualProbe:
    """Install one removable set of hooks; retain native forward computation."""

    def __init__(self, policy, calibration: Path):
        if type(policy).__name__ != "Stage2L1Policy" or policy.training:
            raise ValueError("Current evaluation-mode Stage2L1Policy required")
        self.policy = policy
        self.mode = "full"
        self.enabled = True
        self.utility_override = None
        with np.load(calibration) as data:
            self.means = {key: torch.as_tensor(data[key], dtype=policy.dtype, device=policy.device)
                          for key in ("utility_mean", "film_mean")}
        if self.means["utility_mean"].shape != (9,) or self.means["film_mean"].shape != (5, 512):
            raise ValueError("Calibration shape mismatch")
        if not all(torch.isfinite(x).all() for x in self.means.values()):
            raise ValueError("Nonfinite calibration")
        self.current = {}
        self.original_encode = policy.encode_stage2
        self.handles = []
        for route, module in (("film", policy.utility_projection), ("query", policy.query_projection)):
            self.handles.append(module.register_forward_pre_hook(self._utility_input(route)))
        for index, film in enumerate(policy.film_hypernets):
            self.handles.append(film.network.register_forward_hook(self._film(index)))
        self.handles.append(policy.cross_attention.register_forward_pre_hook(self._attention))
        policy.encode_stage2 = self.encode

    def _utility_input(self, route):
        def hook(module, inputs):
            raw = inputs[0]
            applied = raw
            if self.enabled:
                if self.mode in ("utility_mean", f"utility_{route}_mean"):
                    applied = self.means["utility_mean"].expand_as(raw)
                elif self.mode == "utility_swap":
                    if self.utility_override is None or self.utility_override.shape != raw.shape:
                        raise ValueError("utility_swap needs a same-shaped fixed donor tensor")
                    applied = self.utility_override
            self.current[f"utility_{route}_applied"] = applied.detach().clone()
            return (applied,) if applied is not raw else None
        return hook

    def _film(self, index):
        def hook(module, inputs, output):
            applied = output
            if self.enabled:
                if self.mode == "film_mean":
                    applied = self.means["film_mean"][index].expand_as(output)
                elif self.mode == "film_off":
                    applied = torch.zeros_like(output)
            self.current[f"film_raw_{index}"] = output.detach().clone()
            self.current[f"film_applied_{index}"] = applied.detach().clone()
            return applied if applied is not output else None
        return hook

    def _attention(self, module, inputs):
        self.current["query"] = inputs[0][:, 0].detach().clone()
        self.current["modulated_tokens"] = inputs[1].detach().clone()
        self.current["attention"] = attention_probabilities(module, inputs)[:, :, 0].detach().clone()

    @torch.no_grad()
    def encode(self, observations):
        self.current = {}
        encoded = self.original_encode(observations)
        self.current.update(utility_raw=encoded["u_hat"].detach().clone(),
                            tokens=encoded["tokens"].detach().clone(),
                            context=encoded["z_t"].detach().clone(),
                            conditioning=encoded["conditioning"].detach().clone())
        for kind in ("film_raw", "film_applied"):
            self.current[kind] = torch.stack([self.current.pop(f"{kind}_{i}") for i in range(5)], dim=1)
        return encoded

    def close(self):
        """Restore the original bound method and detach every hook."""
        self.policy.encode_stage2 = self.original_encode
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @torch.no_grad()
    def run(self, observations, mode, noise_seed=None, generator_state=None, donor=None):
        """Native DDPM prediction with explicit matched noise and intermediate trace."""
        if mode not in MODES and mode != "full_repeat":
            raise ValueError(mode)
        self.mode = "full" if mode == "full_repeat" else mode
        self.utility_override = donor
        generator = torch.Generator(device=self.policy.device)
        if generator_state is not None:
            generator.set_state(generator_state.cpu())
        elif noise_seed is not None:
            generator.manual_seed(int(noise_seed))
        else:
            raise ValueError("Supply a fixed seed or a saved generator state")
        output = self.policy.predict_action(observations, generator=generator)
        values = dict(self.current)
        values.update(action=output["action"].detach().clone(),
                      action_pred=output["action_pred"].detach().clone(),
                      action_normalized=self.policy.normalizer["action"].normalize(output["action"]).detach().clone())
        if not all(torch.isfinite(value).all() for value in values.values()):
            raise ValueError("Nonfinite counterfactual inference")
        return values

    def audit(self, baseline, values, mode, donor=None):
        """Require unchanged evidence and verify exactly which utility routes changed."""
        for key in ("tokens", "context", "utility_raw"):
            if not torch.equal(values[key], baseline[key]):
                raise ValueError(f"Intervention changed upstream evidence: {key}")
        for route in ("film", "query"):
            expected = baseline["utility_raw"]
            if mode in ("utility_mean", f"utility_{route}_mean"):
                expected = self.means["utility_mean"].expand_as(expected)
            elif mode == "utility_swap":
                expected = donor
            if not torch.equal(values[f"utility_{route}_applied"], expected):
                raise ValueError(f"Wrong utility intervention on {route}")
        if mode == "film_off":
            if torch.count_nonzero(values["film_applied"]).item() != 0:
                raise ValueError("FiLM off did not produce zero delta-gamma/beta")
            if not torch.equal(values["modulated_tokens"], values["tokens"]):
                raise ValueError("FiLM off did not preserve tokens")
        elif mode == "film_mean":
            expected = self.means["film_mean"].expand_as(values["film_applied"])
            if not torch.equal(values["film_applied"], expected):
                raise ValueError("Incorrect fixed FiLM parameters")
        elif not torch.equal(values["film_applied"], values["film_raw"]):
            raise ValueError("Unrequested direct FiLM intervention")
        if mode in ("full", "full_repeat"):
            for key in baseline:
                if not torch.equal(values[key], baseline[key]):
                    raise ValueError(f"Paired full-repeat differs: {key}")
        return {"upstream_evidence_identical": True, "routes_verified": True,
                "full_repeat_bitwise_equal": True if mode == "full_repeat" else None}


def per_example_metrics(baseline: dict, changed: dict, action_dim: int) -> dict:
    """Describe internal differences and valid action dimensions separately.

Translation and axis-angle scales describe commanded deltas, not executed
displacement; no improvement or correctness is inferred from these magnitudes.
"""
    if action_dim not in (6, 7):
        raise ValueError("Expected task action_dim6 or7")

    def rms(value):
        return value.reshape(value.shape[0], -1).square().mean(-1).sqrt()

    metrics = {}
    for key in ("utility_film_applied", "utility_query_applied", "film_applied", "query", "conditioning"):
        difference = changed[key] - baseline[key]
        metrics[f"{key}_delta_rms"] = rms(difference)
        metrics[f"{key}_relative_delta_norm"] = rms(difference) / rms(baseline[key]).clamp_min(1e-8)
    for index, name in enumerate(("front", "side", "wrist", "left_tactile", "right_tactile")):
        metrics[f"film_{name}_delta_rms"] = rms(changed["film_applied"][:, index] - baseline["film_applied"][:, index])
    metrics["attention_total_variation_mean_head"] = (changed["attention"] - baseline["attention"]).abs().sum(-1).mean(-1) / 2
    metrics["conditioning_cosine"] = torch.nn.functional.cosine_similarity(changed["conditioning"], baseline["conditioning"], dim=-1)
    normalized = changed["action_normalized"][..., :action_dim] - baseline["action_normalized"][..., :action_dim]
    command = changed["action"][..., :action_dim] - baseline["action"][..., :action_dim]
    metrics["action_normalized_delta_rms"] = rms(normalized)
    metrics["translation_command_delta_m_rms"] = rms(command[..., :3] * .01)
    metrics["rotation_command_delta_rad_rms"] = rms(command[..., 3:6] * .05)
    metrics["first_translation_command_delta_m_norm"] = (command[:, 0, :3] * .01).norm(dim=-1)
    metrics["first_rotation_command_delta_rad_norm"] = (command[:, 0, 3:6] * .05).norm(dim=-1)
    if action_dim == 7:
        metrics["gripper_target_delta_m_rms"] = rms(command[..., 6:7])
    return metrics
