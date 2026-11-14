"""RDT-1B token-level OURS port, retaining the official pretrained trunk.

The native 128-D carrier is preserved, with SONIC 78-D in [:78]. Only those
78 dimensions receive supervised loss; [:64] is the actual no-hands motion.
Native 64 action positions are truncated to 40, not interpolated or reset.
Two current camera views use the most-recent native image-position slots;
no new image-history observations are introduced.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .ours import OursBranches
from .notac import StateOnly, is_notac, validate_method


class RDTOurs(nn.Module):
    def __init__(self, runner, contract, *, branch_options=None):
        super().__init__()
        assert runner.action_dim == 128
        assert runner.pred_horizon >= contract['action_horizon'] == 40
        self.runner = runner
        self.horizon = 40
        validate_method(contract)
        self.is_notac = is_notac(contract)
        if self.is_notac:
            self.state_only = StateOnly(runner.model.hidden_size, **(branch_options or {}))
            self.gradient_checkpointing = True
            return
        self.ours = OursBranches(contract, runner.model.hidden_size, runner.img_adaptor[0].in_features,
                                 **(branch_options or {}))
        self.slot_position = nn.Parameter(torch.zeros(1,8,runner.model.hidden_size))
        nn.init.normal_(self.slot_position, std=.02)
        self.gradient_checkpointing = True

    def denoise(self, noisy, timesteps, language, language_mask, image_features, state_current, tactile_history):
        assert noisy.shape[1:] == (40,78)
        b = len(noisy)
        model = self.runner.model
        if self.is_notac:
            state = self.state_only(state_current)
        else:
            tactile, state = self.ours.context(tactile_history,state_current)
        mask = noisy.new_zeros(b,40,128); mask[:,:,:78] = 1
        carrier = F.pad(noisy,(0,50))
        action = self.runner.state_adaptor(torch.cat((carrier,mask),-1))
        time = model.t_embedder(timesteps)[:,None]
        freq = model.freq_embedder(noisy.new_full((b,),50.))[:,None]
        # Preserve official time/frequency/state/action positional alignment.
        if self.is_notac:
            x = torch.cat((time,freq,state,action),1) + model.x_pos_embed[:,:43]
        else:
            positions = torch.cat((model.x_pos_embed[:,:3],self.slot_position,model.x_pos_embed[:,3:43]),1)
            x = torch.cat((time,freq,state,tactile,action),1) + positions
        language = self.runner.lang_adaptor(language)
        language = language + model.lang_cond_pos_embed[:,:language.shape[1]]
        images = self.runner.img_adaptor(image_features)
        # Original RDT order is history x camera x patch; take latest left/right.
        assert model.img_cond_len % 6 == 0
        patches = model.img_cond_len // 6
        assert images.shape[1] == patches * 2
        images = images + model.img_cond_pos_embed[:,3*patches:5*patches]
        for i, block in enumerate(model.blocks):
            cond = language if i % 2 == 0 else images
            cond_mask = language_mask if i % 2 == 0 else None
            if self.training and self.gradient_checkpointing:
                x = checkpoint(block,x,cond,cond_mask,use_reentrant=False)
            else:
                x = block(x,cond,cond_mask)
        tactile_post = x[:,3:3] if self.is_notac else x[:,3:11]
        action_pred = model.final_layer(x[:,-40:])[:,:,:78]
        return action_pred,tactile_post

    def forward(self, *, actions, language, language_mask, image_features, state_current, tactile_history=None,
                tactile_future=None, state_future=None, vision_future=None, noise=None, timesteps=None):
        assert actions.shape[1:] == (40,78)
        noise = torch.randn_like(actions) if noise is None else noise
        timesteps = torch.randint(self.runner.num_train_timesteps,(len(actions),),device=actions.device) if timesteps is None else timesteps
        noisy = self.runner.noise_scheduler.add_noise(actions,noise,timesteps)
        pred,post = self.denoise(noisy,timesteps,language,language_mask,image_features,state_current,tactile_history)
        if self.runner.prediction_type == 'sample': target = actions
        elif self.runner.prediction_type == 'epsilon': target = noise
        else: raise ValueError(self.runner.prediction_type)
        action_loss = F.mse_loss(pred.float(),target.float())
        if self.is_notac:
            return action_loss, {'action':action_loss, **{k:action_loss.new_zeros(()) for k in ('tactile','state','vision')}}
        targets = self.ours.targets(tactile_future,state_future,vision_future)
        auxiliary, losses = self.ours.losses(post,targets)
        return action_loss + auxiliary, {'action':action_loss,**losses}

    @torch.no_grad()
    def sample_actions(self, language, language_mask, image_features, state_current, tactile_history=None, steps=5):
        assert not self.training
        noisy = torch.randn(len(state_current),40,78,device=state_current.device,dtype=state_current.dtype)
        sched = self.runner.noise_scheduler_sample
        sched.set_timesteps(steps)
        for t in sched.timesteps:
            pred,_ = self.denoise(noisy,t.to(noisy.device).expand(len(noisy)),language,language_mask,image_features,state_current,tactile_history)
            noisy = sched.step(pred,t,noisy).prev_sample.to(noisy.dtype)
        # No installed hands: deployment always exposes neutral placeholders.
        noisy[:,:,64:] = 0
        return noisy
