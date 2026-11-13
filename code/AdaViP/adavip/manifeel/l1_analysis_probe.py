"""Read-only L1/S0 probes and explicit evaluation-time interventions.

Hooks preserve the production attention call (need_weights=False). Attention
probabilities are reconstructed separately and never fed back into the policy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("full", "utility_mean", "film_mean", "film_off", "film_scale025",
         "film_scale050", "utility_film_mean", "utility_query_mean")


def attention_probabilities(module: nn.MultiheadAttention, inputs: tuple) -> torch.Tensor:
    """Reconstruct per-head probabilities without changing attention execution."""
    query, key, _ = inputs
    if module.training or not module.batch_first or module.bias_k is not None or module.add_zero_attn:
        raise ValueError("Requires the native evaluation-mode L1 attention")
    width = module.embed_dim
    head_width = width // module.num_heads
    biases = (None,) * 3 if module.in_proj_bias is None else module.in_proj_bias.chunk(3)
    weights = module.in_proj_weight.chunk(3)
    q = F.linear(query, weights[0], biases[0])
    k = F.linear(key, weights[1], biases[1])
    q = q.reshape(q.shape[0], q.shape[1], module.num_heads, head_width).transpose(1, 2)
    k = k.reshape(k.shape[0], k.shape[1], module.num_heads, head_width).transpose(1, 2)
    return ((q / head_width**0.5) @ k.transpose(-2, -1)).softmax(-1)


def calibration_means(arrays: dict, first_success: np.ndarray, action_steps: int) -> dict:
    """Equal episode means of pre-success decision samples, then episode mean.

The entire calibration batch is disjoint from evaluated batches; failures are
included. A successful episode's observations after its first success are not.
"""
    decisions, episodes = arrays["utility_raw"].shape[:2]
    steps = np.arange(decisions) * action_steps
    mask = (first_success[None, :] < 0) | (steps[:, None] < first_success[None, :])
    if mask.shape != (decisions, episodes) or not mask.any(axis=0).all():
        raise ValueError("Every calibration episode needs at least one valid decision")
    result = {}
    for source, target in (("utility_raw", "utility_mean"), ("film_raw", "film_mean")):
        result[target] = np.stack([arrays[source][mask[:, i], i].mean(axis=0)
                                   for i in range(episodes)]).mean(axis=0)
    result["decision_counts"] = mask.sum(axis=0)
    return result


class L1AnalysisProbe:
    """Trace predicted utility, actual FiLM, token norms, and modal attention."""

    def __init__(self, policy, mode: str, calibration: Path | None = None):
        if type(policy).__name__ != "Stage2L1Policy" or policy.training:
            raise ValueError("Analysis requires the current evaluation-mode Stage2L1Policy")
        if mode not in MODES:
            raise ValueError(mode)
        self.policy = policy
        self.mode = mode
        self.calibration = None
        if "mean" in mode:
            if calibration is None:
                raise ValueError("Mean intervention requires independent calibration")
            with np.load(calibration) as data:
                self.calibration = {k: torch.as_tensor(data[k], device=policy.device,
                                                       dtype=policy.dtype)
                                    for k in ("utility_mean", "film_mean")}
            if self.calibration["utility_mean"].shape != (9,) or self.calibration["film_mean"].shape != (5, 512):
                raise ValueError("Unexpected calibration shapes")
        self.enabled = True
        self.capture = True
        self.current = {}
        self.batches = []
        self.audit = {}
        self.original_encode = policy.encode_stage2
        self.handles = [policy.utility_predictor.register_forward_hook(self._utility)]
        for route, module in (("film", policy.utility_projection), ("query", policy.query_projection)):
            self.handles.append(module.register_forward_pre_hook(self._utility_input(route)))
        for i, net in enumerate(policy.film_hypernets):
            self.handles.append(net.network.register_forward_hook(self._film(i)))
            self.handles.append(net.register_forward_hook(self._modulation(i)))
        self.handles.append(policy.cross_attention.register_forward_pre_hook(self._attention))
        policy.encode_stage2 = self.encode

    def _utility(self, module, inputs, output):
        if self.capture:
            self.current["utility_raw"] = output.detach()

    def _utility_input(self, route):
        def hook(module, inputs):
            utility = inputs[0]
            replace = self.enabled and (self.mode == "utility_mean" or
                                        self.mode == f"utility_{route}_mean")
            applied = self.calibration["utility_mean"].expand_as(utility) if replace else utility
            if self.capture:
                self.current[f"utility_{route}_applied"] = applied.detach()
            return (applied,) if replace else None
        return hook

    def _film(self, index):
        def hook(module, inputs, output):
            applied = output
            if self.enabled:
                if self.mode == "film_mean":
                    applied = self.calibration["film_mean"][index].expand_as(output)
                elif self.mode == "film_off":
                    applied = torch.zeros_like(output)
                elif self.mode in ("film_scale025", "film_scale050"):
                    applied = output * (0.25 if self.mode == "film_scale025" else 0.5)
            if self.capture:
                self.current[f"film_raw_{index}"] = output.detach()
                self.current[f"film_applied_{index}"] = applied.detach()
            return applied if applied is not output else None
        return hook

    def _modulation(self, index):
        def hook(module, inputs, output):
            if self.capture:
                token = inputs[0]
                self.current[f"token_norm_{index}"] = token.norm(dim=-1)
                self.current[f"residual_norm_{index}"] = (output - token).norm(dim=-1)
        return hook

    def _attention(self, module, inputs):
        if self.capture:
            self.current["attention"] = attention_probabilities(module, inputs)[:, :, 0].detach()

    @torch.no_grad()
    def encode(self, observations):
        if not self.audit:
            self.enabled = False
            self.capture = False
            expected = self.original_encode(observations)["conditioning"]
            self.capture = True
            control = self.original_encode(observations)["conditioning"]
            error = (expected - control).abs().max().item()
            if not torch.equal(expected, control):
                raise ValueError(f"Trace hooks changed native conditioning: max error {error}")
            self.audit = {"native_conditioning_bitwise_equal": True, "max_error": error}
            self.enabled = True
        self.current = {}
        encoded = self.original_encode(observations)
        batch = {k: v for k, v in self.current.items()
                 if k in ("utility_raw", "utility_film_applied", "utility_query_applied", "attention")}
        for prefix in ("film_raw", "film_applied", "token_norm", "residual_norm"):
            batch[prefix] = torch.stack([self.current[f"{prefix}_{i}"] for i in range(5)], dim=1)
        batch["conditioning_norm"] = encoded["conditioning"].norm(dim=-1)
        self.batches.append({k: v.detach().cpu().numpy().copy() for k, v in batch.items()})
        return encoded

    def save(self, directory: Path, make_calibration: bool = False) -> dict:
        arrays = {k: np.stack([b[k] for b in self.batches]) for k in self.batches[0]}
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("Nonfinite analysis traces")
        raw, applied = arrays["film_raw"], arrays["film_applied"]
        checks = {"finite": True, "attention_sum_error": float(np.abs(arrays["attention"].sum(-1) - 1).max())}
        if self.mode == "film_off":
            assert np.count_nonzero(applied) == 0
            assert np.count_nonzero(arrays["residual_norm"]) == 0
        elif self.mode in ("film_scale025", "film_scale050"):
            np.testing.assert_array_equal(applied, raw * (0.25 if self.mode == "film_scale025" else 0.5))
        elif self.mode == "film_mean":
            expected = self.calibration["film_mean"].cpu().numpy()
            np.testing.assert_array_equal(applied, np.broadcast_to(expected, applied.shape))
        else:
            np.testing.assert_array_equal(applied, raw)
        for route in ("film", "query"):
            actual = arrays[f"utility_{route}_applied"]
            replace = self.mode in ("utility_mean", f"utility_{route}_mean")
            expected = (np.broadcast_to(self.calibration["utility_mean"].cpu().numpy(), actual.shape)
                        if replace else arrays["utility_raw"])
            np.testing.assert_array_equal(actual, expected)
        checks["intervention_verified"] = True
        np.savez_compressed(directory / "analysis_trace.npz", **arrays)
        if make_calibration:
            with np.load(directory / "rollouts.npz") as rollouts:
                means = calibration_means(arrays, rollouts["first_success_step"], self.policy.n_action_steps)
            np.savez_compressed(directory / "calibration.npz", **means)
        report = {"mode": self.mode, "decisions": len(self.batches),
                  "episodes": int(arrays["utility_raw"].shape[1]),
                  "action_steps": int(self.policy.n_action_steps),
                  "audit": self.audit, "checks": checks,
                  "attention": "separate projected-Q/K reconstruction; production kernel unchanged",
                  "utility_units": "predicted training-RMS-normalized signed Teacher loss difference",
                  "calibration": "independent rollout batch; equal-episode pre-success means" if make_calibration else None}
        (directory / "analysis_check.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
