"""USB ablations preserving the upstream DP architecture and loss exactly."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from torch import Tensor

from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from manifeel.dataset.manifeel_dataset_equidp import ManifeelDataset
from adavip.manifeel.single_task_teacher import SingleTaskTeacherDataset
from adavip.manifeel.single_task_teacher_workspace import SingleTaskTeacherWorkspace


def removal_conditions(image_keys: list[str]) -> tuple[tuple[str, ...], Tensor]:
    """Uniform single-sensor/group removals; state is never part of this mask."""
    names = ["full", *image_keys]
    masks = [torch.ones(len(image_keys), dtype=torch.bool)]
    for index in range(len(image_keys)):
        mask = masks[0].clone()
        mask[index] = False
        masks.append(mask)
    if len(image_keys) > 2:
        for name, tactile in (("all_cameras", False), ("both_tactile", True)):
            mask = torch.tensor([("tactile" in key) != tactile for key in image_keys])
            if any(torch.equal(mask, single) for single in masks):
                continue
            names.append(name)
            masks.append(mask)
    return tuple(names), torch.stack(masks)


class USBDropoutEncoder(MultiImageObsEncoder):
    """Zero selected ResNet feature blocks before the upstream concatenation.

    No learned missing tokens, projections, flags or fusion layers are added.
    One presence mask is repeated across both frames of an observation window.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.share_rgb_model or self.low_dim_keys != ["state"]:
            raise ValueError("USB requires independent image encoders and state only")
        self.presence: Tensor | None = None

    def forward(self, obs_dict):
        features = super().forward(obs_dict)
        if self.presence is None:
            return features
        state_dim = self.key_shape_map["state"][0]
        image_dim, remainder = divmod(features.shape[-1] - state_dim, len(self.rgb_keys))
        if remainder or self.presence.shape != (len(features), len(self.rgb_keys)):
            raise ValueError("Invalid image-feature removal mask")
        mask = torch.cat((self.presence.repeat_interleave(image_dim, dim=-1),
                          torch.ones(len(features), state_dim, dtype=torch.bool, device=features.device)), -1)
        return torch.where(mask, features, torch.zeros_like(features))


class USBDropoutPolicy(DiffusionUnetImagePolicy):
    """Use upstream epsilon MSE, with a separately sampled sensor intervention."""

    def __init__(self, dropout_probability: float = 0., **kwargs):
        super().__init__(**kwargs)
        if not 0 <= dropout_probability <= 1 or not self.obs_as_global_cond:
            raise ValueError("Expected global conditioning and a valid dropout probability")
        self.condition_names, masks = removal_conditions(self.obs_encoder.rgb_keys)
        self.register_buffer("condition_presence", masks, persistent=False)
        self.register_buffer("condition_probabilities", torch.tensor(
            [1 - dropout_probability] + [dropout_probability / (len(masks) - 1)] * (len(masks) - 1)),
            persistent=False)

    def sample_condition_ids(self, batch_size: int, generator=None) -> Tensor:
        return torch.multinomial(self.condition_probabilities, batch_size, replacement=True, generator=generator)

    def losses(self, batch: dict, condition_ids: Tensor) -> Tensor:
        # IDs are sampled by the workspace on its own checkpointed RNG stream.
        # Reuse the upstream compute_loss to preserve its exact normalization,
        # noise draw, timestep draw, inpainting mask and MSE reduction order.
        self.obs_encoder.presence = self.condition_presence[condition_ids].repeat_interleave(self.n_obs_steps, 0)
        try:
            loss = super().compute_loss(batch)
        finally:
            self.obs_encoder.presence = None
        return loss.expand(len(batch["action"]))

    def compute_loss(self, batch: dict) -> Tensor:
        ids = self.sample_condition_ids(len(batch["action"])) if self.training else torch.zeros(
            len(batch["action"]), dtype=torch.long, device=self.device)
        return self.losses(batch, ids).mean()


class USBUpstreamDataset(SingleTaskTeacherDataset):
    """Retain upstream whole-store normalization and exact sequence windows."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.manifest["normalization"] = "whole_store_upstream"

    def get_normalizer(self, mode="limits", **kwargs):
        return ManifeelDataset.get_normalizer(self, mode=mode, **kwargs)


class USBDropoutWorkspace(SingleTaskTeacherWorkspace):
    """Resumable training, no validation/rollouts, permanent periodic snapshots."""

    def __init__(self, cfg, output_dir=None):
        if int(cfg.runtime.validate_every) != 0:
            raise ValueError("USB dropout experiment forbids training-time evaluation")
        super().__init__(cfg, output_dir)

    def _log_first_gradients(self):
        encoder = self.model.obs_encoder
        self.log("first_gradient_check", image_grad_norms={key: float(
            next(encoder.key_model_map[key].parameters()).grad.norm()) for key in encoder.rgb_keys})

    def validate(self, *args, **kwargs):
        raise RuntimeError("Training-time validation is disabled")

    def save(self, tag="latest"):
        path = super().save(tag)
        if tag.startswith("epoch") and self.cfg.runtime.archive_dir:
            archive = Path(self.cfg.runtime.archive_dir)
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / path.name
            temporary = target.with_suffix(".partial")
            shutil.copy2(path, temporary)
            temporary.replace(target)
        return path
