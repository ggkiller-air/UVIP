"""Complete CogACT OURS: strict official VLM/DiT loading, causal SONIC inputs.

Two synchronized current stereo views are concatenated as visual patches after
BOS. The final EOS hidden state conditions the official action DiT, as upstream.
No OpenVLA model weights are used: only its public Llama-2 tokenizer/config.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch
from torch import nn
import timm
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from .cogact import CogACTOursHead
from .vendor.tactile_encoder import ema_update
from .notac import is_notac


def upstream_imports(repo, openvla_repo):
    sys.path.insert(0, str(repo))
    # Import model modules without the unused TensorFlow/RLDS dataset stack.
    for name, directory in [('prismatic', 'prismatic'), ('prismatic.models', 'prismatic/models')]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(Path(openvla_repo)/directory)]
            sys.modules[name] = module
    from prismatic.models.backbones.vision.dinosiglip_vit import DinoSigLIPViTBackbone
    from prismatic.util.nn_utils import FusedMLPProjector
    from prismatic.models.backbones.llm.prompting.base_prompter import PurePromptBuilder
    from action_model.action_model import ActionModel
    return DinoSigLIPViTBackbone, FusedMLPProjector, PurePromptBuilder, ActionModel


def make_vision(repo, openvla_repo):
    Vision, _, _, _ = upstream_imports(repo, openvla_repo)
    create = timm.create_model
    def no_download(*args, **kwargs):
        kwargs['pretrained'] = False
        return create(*args, **kwargs)
    with patch.object(timm, 'create_model', no_download):
        return Vision('dinosiglip-vit-so-224px', 'resize-naive')


def prompt_ids(models, contract, repo, openvla_repo):
    _, _, Prompt, _ = upstream_imports(repo, openvla_repo)
    root = Path(models)/'cogact-tokenizer-openvla'
    assert (root/'VERIFIED_ASSETS.json').exists()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side='right')
    assert tokenizer.bos_token_id == 1 and tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 32000 and len(tokenizer) == 32001
    builder = Prompt('llama2')
    builder.add_turn(role='human', message=f"What action should the robot take to {contract['prompt'].lower()}?")
    ids = tokenizer(builder.get_prompt(), return_tensors='pt').input_ids[0]
    assert ids[0] == 1
    return torch.cat((ids, torch.tensor([29871, 2]))), tokenizer


class CogACTPolicy(nn.Module):
    def __init__(self, models, contract, repo, openvla_repo):
        super().__init__()
        models = Path(models)
        official = models/'CogACT-Base'
        meta = json.loads((official/'VERIFIED_ASSETS.json').read_text())
        assert meta['revision'] == '6550bf0992f162fc5d74f14ffee30771a9433363'
        _, Projector, _, Action = upstream_imports(repo, openvla_repo)
        weights = torch.load(official/'checkpoints/CogACT-Base.pt', map_location='cpu',
                             mmap=True, weights_only=True)['model']
        assert set(weights) == {'vision_backbone', 'llm_backbone', 'projector', 'action_model'}
        self.vision = make_vision(repo, openvla_repo)
        self.vision.load_state_dict(weights['vision_backbone'], strict=True)
        self.projector = Projector(2176, 4096)
        self.projector.load_state_dict(weights['projector'], strict=True)
        cfg = json.loads((models/'cogact-tokenizer-openvla/config.json').read_text())['text_config']
        cfg = LlamaConfig(**cfg)
        assert cfg.vocab_size == 32064 and cfg.hidden_size == 4096
        cfg._attn_implementation = 'sdpa'
        cfg.use_cache = False
        self.llm = LlamaForCausalLM(cfg)
        self.llm.load_state_dict({k.removeprefix('llm.'): v for k,v in weights['llm_backbone'].items()}, strict=True)
        self.llm.lm_head.requires_grad_(False)  # Cognition only, no language logits/loss.
        self.llm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        action = Action(token_size=4096, model_type='DiT-B', in_channels=7,
                        future_action_window_size=15, past_action_window_size=0)
        action.load_state_dict(weights['action_model'], strict=True)
        self.head = CogACTOursHead(action, contract, vision_dim=2176)
        # Upstream TIMM forward overrides contain closures bound to each ViT.
        # deepcopy would retain those closures and could call the student from
        # the teacher. Construct independently, then load identical weights.
        if not is_notac(contract):
            self.teacher_vision = make_vision(repo, openvla_repo)
            self.teacher_vision.load_state_dict(weights['vision_backbone'], strict=True)
            self.teacher_vision.requires_grad_(False).eval()
        self.contract = contract
        self.register_buffer('input_ids', prompt_ids(models, contract, repo, openvla_repo)[0])
        self.load_audit = dict(strict_modules=list(weights), public_tokenizer_revision=
                              '47a0ec7fc4ec123775a391911046cf33cf9ed83f',
                              pretrained_revision=meta['revision'],
                              weights_source='CogACT/CogACT-Base ONLY',
                              all_targets=None if is_notac(contract) else 'absolute', image_views=2,
                              trainable='vision + projector + Llama decoder + DiT + '+('state adaptor (NoTac)' if is_notac(contract) else 'OURS'))
        del weights

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self,'teacher_vision'): self.teacher_vision.eval()
        return self

    def cognition(self, current_dino, current_siglip):
        b = len(current_dino)
        patches = self.vision(dict(dino=current_dino.flatten(0,1), siglip=current_siglip.flatten(0,1)))
        patches = patches.reshape(b, 512, 2176)
        visual = self.projector(patches)
        ids = self.input_ids[None].expand(b,-1)
        text = self.llm.model.embed_tokens(ids)
        embeddings = torch.cat((text[:,:1], visual, text[:,1:]),1)
        out = self.llm.model(inputs_embeds=embeddings, use_cache=False, return_dict=True)
        return out.last_hidden_state[:,-1:]

    @torch.no_grad()
    def future_vision(self, future_dino, future_siglip):
        b = len(future_dino)
        d = future_dino.flatten(0,2); s = future_siglip.flatten(0,2)
        pieces = [self.teacher_vision(dict(dino=d[i:i+2],siglip=s[i:i+2])).mean(1)
                  for i in range(0,len(d),2)]
        return torch.cat(pieces).reshape(b,4,2,2176).mean(2)

    def forward(self, *, current_dino, current_siglip, future_dino=None, future_siglip=None,
                inference=False, **batch):
        context = self.cognition(current_dino, current_siglip)
        if inference:
            return self.head(inference=True, cognition=context,
                             state_current=batch['state_current'], tactile_history=batch.get('tactile_history'))
        if is_notac(self.contract):
            return self.head(cognition=context, **batch)
        target = self.future_vision(future_dino, future_siglip)
        return self.head(cognition=context, vision_future=target, **batch)
