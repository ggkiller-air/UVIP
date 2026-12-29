"""Single-right T-Rex policy using the upstream cascaded sampler."""

import sys
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)

from check import HERE, read

sys.path.insert(0, str(HERE / "reference" / "T-Rex"))
from qwen_vla import (
    Qwen3VLVLAModel,
    extend_position_ids_for_flare,
    split_slow_fast_embeds,
)
from qwen_vla.modeling_qwen3vl_mot import Qwen3VLRotaryEmbeddingWrapper


class Trex(nn.Module):
    def __init__(self, root):
        super().__init__()
        cfg = Qwen3VLConfig.from_pretrained(root, local_files_only=True)
        self.cfg = cfg
        self.processor = AutoProcessor.from_pretrained(
            root / "processor", local_files_only=True
        )
        args = read(root / "training_args.json")
        self.steps = {
            "num_steps_total": args["cascaded_total_steps"],
            "split_step": args["cascaded_split_step"],
        }
        cfg.vision_config._attn_implementation = "sdpa"
        with torch.device("meta"):
            net = Qwen3VLVLAModel(
                cfg.text_config,
                action_dim=29,
                action_chunk=16,
                image_token_id=cfg.image_token_id,
                use_tactile_deform=True,
                tactile_intermediate_size=1536,
                n_flare_tokens_per_frame=4,
                n_flare_steps=8,
                use_tactile_vqvae=True,
                vqvae_config=args["vqvae_config"],
            )
            net.visual = Qwen3VLVisionModel(cfg.vision_config)
            # The upstream buffers assume two hands. This export already contains one.
            for key in ("tacf6_vqvae_min", "tacf6_vqvae_max", "tacf6_vqvae_mask"):
                setattr(net, key, getattr(net, key).new_empty(30))
        net.model.rotary_emb = Qwen3VLRotaryEmbeddingWrapper(cfg.text_config)
        net.visual.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(
            cfg.vision_config.hidden_size // cfg.vision_config.num_heads // 2
        )
        self.net = net

    def slow(self, images, instruction):
        """Cache the visual prefix and intermediate action state for this chunk."""
        net = self.net
        device = net.flare_queries.device
        views = [
            Image.fromarray(im).resize((384, 288), Image.Resampling.LANCZOS)
            for im in images
        ]
        content = [{"type": "image"}, {"type": "text", "text": instruction}]
        content.extend({"type": "image"} for _ in views[1:])
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p = self.processor(text=prompt, images=views, return_tensors="pt")
        if (p.input_ids == net.image_token_id).sum().item() != 108 * len(views):
            raise ValueError("Unexpected Qwen image grid")
        pos, _ = Qwen3VLModel.get_rope_index(
            SimpleNamespace(config=self.cfg),
            input_ids=p.input_ids,
            image_grid_thw=p.image_grid_thw,
            attention_mask=p.attention_mask,
        )
        ids = p.input_ids.to(device)
        embeds = net.prepare_inputs_embeds(
            ids, p.pixel_values, p.image_grid_thw.to(device)
        )
        slow, wrist = split_slow_fast_embeds(embeds, ids, net.image_token_id, 108)
        pos = extend_position_ids_for_flare(
            pos[..., : slow.size(1)], net.n_flare_tokens
        ).to(device)
        partial = net.forward_flow_action_partial(
            inputs_embeds=torch.cat([slow, net.flare_queries], dim=1),
            fast_embeds=wrist if wrist.size(1) else None,
            position_ids=pos,
            noise=torch.randn(1, 16, 29, device=device, dtype=torch.bfloat16),
            refresh_clean_kv=True,
            **self.steps,
        )
        return pos, partial

    def fast(self, snapshot, f6, history, deform):
        """Re-use one slow snapshot with a fresh, synchronized right-hand observation."""
        pos, (x, kv, count, tau) = snapshot
        return self.net.tactile_flow_continue(
            cached_kv=kv,
            latent_position_ids=pos,
            n_action_in_cache=count,
            x_split=x,
            tau_split=tau,
            tactile_f6=f6,
            tactile_f6_history=history,
            tactile_deform=deform,
            **self.steps,
        )[0]
