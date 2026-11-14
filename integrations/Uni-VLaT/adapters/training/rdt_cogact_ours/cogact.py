"""CogACT action-DiT adapter for SONIC actions and tactile prediction.

Load the pretrained 7-D, 16-action model before replacing its embodiment-specific
I/O layers and action positions.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .ours import OursBranches
from .notac import StateOnly, is_notac, validate_method


class CogACTOursHead(nn.Module):
    def __init__(self, action_model, contract, vision_dim=2176, *, branch_options=None):
        super().__init__()
        self.action_model = action_model
        validate_method(contract)
        self.is_notac = is_notac(contract)
        net = action_model.net
        assert net.in_channels == 7 and not net.learn_sigma
        width = net.x_embedder.linear.out_features
        net.x_embedder.linear = nn.Linear(78,width)
        net.history_embedder.linear = nn.Linear(78,width)
        # History embedding is unused in upstream (past_action_window_size=0).
        net.history_embedder.requires_grad_(False)
        net.final_layer.linear = nn.Linear(width,78)
        nn.init.zeros_(net.final_layer.linear.weight); nn.init.zeros_(net.final_layer.linear.bias)
        net.in_channels=78; net.out_channels=78
        action_model.in_channels=78
        positions = net.positional_embedding.detach()
        action_positions = F.interpolate(positions[1:].T[None],size=40,mode='linear',align_corners=False)[0].T
        net.positional_embedding = nn.Parameter(torch.cat((positions[:1],action_positions),0))
        net.future_action_window_size = 39
        action_model.future_action_window_size = 39
        self.extra_positions = nn.Parameter(torch.empty(1,1 if self.is_notac else 9,width))
        nn.init.normal_(self.extra_positions,std=.02)
        if self.is_notac:
            self.state_only = StateOnly(width,**(branch_options or {}))
        else:
            self.ours = OursBranches(contract,width,vision_dim,**(branch_options or {}))
        self.gradient_checkpointing=True
        self.reinitialized_keys = ['net.x_embedder.linear.*','net.history_embedder.linear.*','net.final_layer.linear.*']

    def denoise(self,noisy,timesteps,cognition,state_current,tactile_history):
        assert noisy.shape[1:] == (40,78)
        net=self.action_model.net
        if self.is_notac:
            state=self.state_only(state_current)
        else:
            tac,state=self.ours.context(tactile_history,state_current)
        cond=net.t_embedder(timesteps)[:,None]+net.z_embedder(cognition,self.training)
        action=net.x_embedder(noisy)
        x=torch.cat((cond,state,action) if self.is_notac else (cond,state,tac,action),1)
        pos=torch.cat((net.positional_embedding[:1][None],self.extra_positions,net.positional_embedding[1:][None]),1)
        x=x+pos
        for block in net.blocks:
            x=checkpoint(block,x,use_reentrant=False) if self.training and self.gradient_checkpointing else block(x)
        return net.final_layer(x[:,-40:]),x[:,2:2] if self.is_notac else x[:,2:10]

    def forward(self, *, cognition, state_current, tactile_history=None, actions=None,
                tactile_future=None, state_future=None, vision_future=None,
                noise=None, timesteps=None, inference=False):
        if inference:
            a = self.action_model
            if a.ddim_diffusion is None: a.create_ddim(5)
            noise = torch.randn(len(cognition),40,78,device=cognition.device)
            def denoise(x,t):
                return self.denoise(x,t,cognition,state_current,tactile_history)[0]
            action = a.ddim_diffusion.ddim_sample_loop(denoise, noise.shape, noise=noise,
                          clip_denoised=False, device=noise.device, progress=False)
            action[:,:,64:] = 0
            return action
        diffusion=self.action_model.diffusion
        noise=torch.randn_like(actions) if noise is None else noise
        timesteps=torch.randint(diffusion.num_timesteps,(len(actions),),device=actions.device) if timesteps is None else timesteps
        noisy=diffusion.q_sample(actions,timesteps,noise)
        pred,post=self.denoise(noisy,timesteps,cognition,state_current,tactile_history)
        action_loss=F.mse_loss(pred.float(),noise.float())
        if self.is_notac:
            return action_loss, {'action':action_loss, **{k:action_loss.new_zeros(()) for k in ('tactile','state','vision')}}
        auxiliary,losses=self.ours.losses(post,self.ours.targets(tactile_future,state_future,vision_future))
        return action_loss+auxiliary,{'action':action_loss,**losses}
