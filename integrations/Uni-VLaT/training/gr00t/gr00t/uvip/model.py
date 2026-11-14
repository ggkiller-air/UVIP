"""Native GR00T integration at Qwen's pre-fusion boundary and tactile slots."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature

from .modules import UtilityModulation, add_action_lora, film, vision_masks


def install_uvip(model):
    """Attach adapters after loading a Teacher, or before restoring a UVIP model.

    All inherited weights are retained. Only action attention LoRA and the new
    observation/utility/FiLM modules train, matching existing native UVIP routes.
    """
    if hasattr(model, "uvip"):
        raise ValueError("UVIP is already installed")
    model.requires_grad_(False)
    cfg = model.config
    # Do not alter the native RNG stream merely by attaching identity adapters.
    devices=[model.device.index or 0] if model.device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        model.uvip = UtilityModulation(cfg.backbone_embedding_dim, cfg.input_embedding_dim,
                                      cfg.use_tactile, cfg.uvip_context_dim)
        count = add_action_lora(model.action_head.model, cfg.uvip_lora_rank)
    if not count:
        raise ValueError("No native action attention projections found")
    # HF constructs modules on meta during from_pretrained; loading will place
    # their checkpoint tensors. A live Teacher can be adapted directly in-place.
    if any(parameter.is_meta for parameter in model.uvip.parameters()):
        model.uvip.to(dtype=model.dtype)
    else:
        model.uvip.to(device=model.device, dtype=model.dtype)
    cfg.uvip_enabled = True


def condition_forward(model, inputs, *, removal=None, inference=False, options=None, encode_only=False):
    """Run native policy with optional input removal and/or student modulation.

    The pre-hook executes BEFORE any language self-attention. It covers Qwen's
    deep-stack vision bypass as well as ordinary image embeddings. Removal is
    token masking, never black-image substitution. The temporary hook is always
    removed, including exceptions; no Teacher is kept in the Student object.
    """
    backbone_inputs, action_inputs = model.prepare_input(dict(inputs))
    head = model.action_head
    student = hasattr(model, "uvip")
    if student:
        model.backbone.eval()
        if head.use_tactile:
            head.tactile_encoder.eval()
            if head.use_tactile_temporal:
                head.tactile_temporal_encoder.eval()
    state = action_inputs.state[:, :model.config.state_history_length]
    state = state.reshape(state.shape[0], 1, -1)
    state_features = head.state_encoder(state, action_inputs.embodiment_id)
    tactile = (head._tactile_features(action_inputs, state.shape[0], state.device)
               if head.use_tactile else None)
    groups = ("V1", "V2", "P", "L") + (("T",) if tactile is not None else ())
    if removal is not None and removal not in (*groups, "vision"):
        raise ValueError(f"Unknown removal {removal}")
    if student and removal is not None:
        raise ValueError("Teacher interventions cannot be applied to Student training")
    masks = vision_masks(backbone_inputs.input_ids, backbone_inputs.attention_mask,
                         model.backbone.model.config.image_token_id)
    keep = backbone_inputs.attention_mask.bool().clone()
    removed_views = ("V1", "V2") if removal == "vision" else (removal,)
    for name in removed_views:
        if name in masks:
            keep &= ~masks[name]
    if not keep.any(1).all():
        raise ValueError("Intervention removed every VLM token")
    removed = backbone_inputs.attention_mask.bool() & ~keep
    action_inputs["_uvip_state_features"] = (torch.zeros_like(state_features)
                                             if removal == "P" else state_features)
    if tactile is not None:
        action_inputs["_uvip_tactile_features"] = (torch.zeros_like(tactile)
                                                   if removal == "T" else tactile)
    captured = {}

    def before_language(module, args, kwargs):
        value = kwargs["inputs_embeds"]
        params = None
        if student:
            tokens = {k: value for k in ("V1", "V2", "L")}
            token_masks = dict(masks)
            tokens["P"] = state_features
            token_masks["P"] = torch.ones(state_features.shape[:2], device=value.device, dtype=torch.bool)
            if tactile is not None:
                tokens["T"] = tactile
                token_masks["T"] = torch.ones(tactile.shape[:2], device=value.device, dtype=torch.bool)
            utility, params = model.uvip(tokens, token_masks)
            captured["utility"] = utility
            if tactile is not None:
                action_inputs["_uvip_tactile_features"] = film(tactile, params["T"])
            for name in ("V1", "V2"):
                value = torch.where(masks[name][..., None], film(value, params[name]), value)
        kwargs["inputs_embeds"] = value.masked_fill(removed[..., None], 0)
        kwargs["attention_mask"] = keep.to(backbone_inputs.attention_mask.dtype)
        visual_mask = kwargs.get("visual_pos_masks")
        deep = kwargs.get("deepstack_visual_embeds")
        if deep is not None:
            if visual_mask is None or visual_mask.shape != keep.shape:
                raise ValueError("Unsupported Qwen deep-stack mask layout")
            batch_indices = torch.arange(len(value), device=value.device)[:, None].expand_as(keep)[visual_mask]
            transformed = []
            for features in deep:
                for name in ("V1", "V2"):
                    selected = masks[name][visual_mask]
                    if params is not None:
                        gamma, beta = params[name]
                        changed = features * (1 + gamma[batch_indices]) + beta[batch_indices]
                        features = torch.where(selected[:, None], changed, features)
                transformed.append(features.masked_fill(removed[visual_mask][:, None], 0))
            kwargs["deepstack_visual_embeds"] = transformed
        captured["called"] = True
        return args, kwargs

    language = model.backbone.model.language_model
    hook = language.register_forward_pre_hook(before_language, with_kwargs=True)
    try:
        backbone_outputs = model.backbone(backbone_inputs)
    finally:
        hook.remove()
    if not captured.get("called"):
        raise RuntimeError("Qwen pre-fusion hook did not execute")
    backbone_outputs["backbone_attention_mask"] = keep
    backbone_outputs["backbone_features"] = backbone_outputs.backbone_features.masked_fill(removed[..., None], 0)
    if encode_only:
        return backbone_outputs, action_inputs
    if inference:
        # Native inference expects current state only; future targets never enter it.
        action_inputs["state"] = action_inputs.state[:, :model.config.state_history_length]
        output = head.get_action(backbone_outputs, action_inputs, options)
    else:
        if model.training and getattr(model.config, "dream_vision", False) and "future_pixel_values" in backbone_inputs:
            action_inputs["vision_target"] = model._compute_vision_target(backbone_inputs)
            if model.config.use_delta_targets:
                action_inputs["vision_current"] = model._compute_current_vision_latent(backbone_inputs)
        output = head(backbone_outputs, action_inputs)
    if student:
        output["uvip_utility"] = captured["utility"]
    return BatchFeature(output)


def uvip_forward(model, inputs, *, inference=False, options=None):
    output = condition_forward(model, inputs, inference=inference, options=options)
    if model.training and not inference:
        if "uvip_target" not in inputs:
            raise ValueError("UVIP training requires matched offline Teacher utility labels")
        target = inputs["uvip_target"].to(output.uvip_utility.device).float()
        if target.shape != output.uvip_utility.shape or not torch.isfinite(target).all():
            raise ValueError("Invalid utility label shape or non-finite labels")
        utility_loss = F.smooth_l1_loss(output.uvip_utility.float(), target / model.uvip.utility_rms.float())
        output["utility_loss"] = utility_loss
        output["loss"] = output.loss + model.config.uvip_utility_weight * utility_loss
    return output


def action_loss_per_sample(output):
    """Keep the native valid-action denominator and epsilon for each window."""
    mask = output['action_mask'].float()
    if not (mask.sum((1, 2)) > 0).all():
        raise ValueError("Empty action supervision")
    return output['action_loss'].float().sum((1, 2)) / (mask.sum((1, 2)) + 1e-6)


@torch.no_grad()
def paired_utilities(teacher, inputs, noises, times):
    """K paired native flow losses; explicit noise/time are identical per condition."""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()) or hasattr(teacher, "uvip"):
        raise ValueError("Labels require a frozen native Teacher in eval mode")
    names = ("V1", "V2", "P", "L") + (("T",) if teacher.config.use_tactile else ()) + ("vision",)
    if len(noises) != len(times) or len(times) == 0:
        raise ValueError("Noise/time draw counts must match and be nonempty")
    # Reuse only observation encoding across noise draws; never cached causal KV
    # across different removals. The native action head mutates backbone outputs.
    losses = []
    for removal in (None, *names):
        backbone, action = condition_forward(teacher, inputs, removal=removal, encode_only=True)
        draws = []
        for noise, time in zip(noises, times):
            draw = BatchFeature(dict(action, _flow_noise=noise, _flow_time=time))
            draws.append(action_loss_per_sample(teacher.action_head(BatchFeature(dict(backbone)), draw)))
        losses.append(torch.stack(draws))
    values = torch.stack(losses[1:], -1) - losses[0][..., None]
    return values.mean(0), values.var(0, unbiased=len(values) > 1)
