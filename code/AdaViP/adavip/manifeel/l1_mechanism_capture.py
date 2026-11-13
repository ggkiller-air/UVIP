"""Capture fixed observations and apply audited pre-success geometry gates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from adavip.manifeel.l1_analysis_probe import L1AnalysisProbe
from adavip.manifeel.task_protocol import DEFAULT_TASK_SPECS

THRESHOLDS = {'nut_bolt_assembly': .018, 'peg_reorientation': .03, 'peg_insertion': .0089916}
CAPTURE_DECISIONS = (0, 8, 16, 24, 32, 40, 48, 56, 62)

class MechanismProbe(L1AnalysisProbe):
    def __init__(self, policy, mode, calibration, task, directory, recorder_holder, capture=False):
        self.mechanism_mode = mode
        self.scope = mode.rsplit('_', 1)[-1] if mode != 'full' else 'all'
        base = mode.rsplit('_', 1)[0] if mode != 'full' else 'full'
        if base not in ('full', 'utility_mean', 'film_mean') or self.scope not in ('all', 'near', 'far'):
            raise ValueError(mode)
        self.active_mask = None
        super().__init__(policy, base, calibration)
        self.task = task
        self.directory = Path(directory)
        self.holder = recorder_holder
        self.capture_states = capture
        self.decision = 0
        self.geometry = []
        self.native_predict = policy.predict_action
        policy.predict_action = self.predict
        if capture:
            (self.directory/'captures').mkdir()

    def _utility_input(self, route):
        def hook(module, inputs):
            utility = inputs[0]
            applied = utility
            if self.enabled and self.mode == 'utility_mean':
                applied = torch.where(self.active_mask[:, None], self.calibration['utility_mean'][None], utility)
            if self.capture:
                self.current[f'utility_{route}_applied'] = applied.detach()
            return (applied,) if applied is not utility else None
        return hook

    def _film(self, index):
        def hook(module, inputs, output):
            applied = output
            if self.enabled and self.mode == 'film_mean':
                applied = torch.where(self.active_mask[:, None], self.calibration['film_mean'][index][None], output)
            if self.capture:
                self.current[f'film_raw_{index}'] = output.detach()
                self.current[f'film_applied_{index}'] = applied.detach()
            return applied if applied is not output else None
        return hook

    def _geometry(self):
        recorder = self.holder[0]
        task = recorder.env.envs
        d = (task.keypoints_plug-task.keypoints_socket).norm(dim=-1).mean(-1)
        ever = (np.stack(recorder.success).any(0) if recorder.success else np.zeros(len(d), bool))
        ever = torch.as_tensor(ever, device=d.device, dtype=torch.bool)
        near = d <= THRESHOLDS[self.task] + .005
        active = (~ever) & (near if self.scope == 'near' else ~near) if self.scope != 'all' else torch.zeros_like(near)
        self.active_mask = active
        values = dict(distance_m=d.detach().cpu().numpy().copy(), near=near.cpu().numpy().copy(),
                      ever_success=ever.cpu().numpy().copy(), active=active.cpu().numpy().copy())
        for key in ('plug_pos','socket_pos','plug_quat','socket_quat','fingertip_midpoint_pos'):
            values[key] = getattr(task,key).detach().cpu().numpy().copy()
        return values

    @torch.no_grad()
    def predict(self, obs_dict, presence=None, generator=None):
        geometry = self._geometry()
        self.geometry.append(geometry)
        snapshot = None
        if self.capture_states and self.decision in CAPTURE_DECISIONS:
            if generator is None:
                raise ValueError('Independent diffusion generator required')
            snapshot = dict(observations={k:v.detach().cpu().clone() for k,v in obs_dict.items()},
                            generator_state=generator.get_state().cpu().clone(), decision=self.decision,
                            control_step=self.decision*self.policy.n_action_steps,
                            environment_indices=list(range(len(self.active_mask))), geometry=geometry,
                            task_id=self.task, action_dim=next(s.action_dim for s in DEFAULT_TASK_SPECS if s.task_id==self.task), device=str(self.policy.device))

        result = self.native_predict(obs_dict, presence=presence, generator=generator)
        if snapshot is not None:
            snapshot.update(original_action=result['action'].detach().cpu().clone(),
                            original_action_pred=result['action_pred'].detach().cpu().clone())
            torch.save(snapshot, self.directory/'captures'/f'capture_{self.decision:03d}.pt')
        self.decision += 1
        return result

    def save(self, directory):
        arrays = {k: np.stack([b[k] for b in self.batches]) for k in self.batches[0]}
        geo = {k:np.stack([g[k] for g in self.geometry]) for k in self.geometry[0]}
        mask = geo['active']
        assert not np.any(mask & geo['ever_success'])
        assert mask.shape == arrays['utility_raw'].shape[:2]
        assert all(np.isfinite(v).all() for v in arrays.values())
        for route in ('film','query'):
            expected = arrays['utility_raw']
            if self.mode == 'utility_mean':
                expected = np.where(mask[...,None], self.calibration['utility_mean'].cpu().numpy(), expected)
            np.testing.assert_array_equal(arrays[f'utility_{route}_applied'], expected)
        expected = arrays['film_raw']
        if self.mode == 'film_mean':
            expected = np.where(mask[...,None,None], self.calibration['film_mean'].cpu().numpy(), expected)
        np.testing.assert_array_equal(arrays['film_applied'], expected)
        np.savez_compressed(directory/'analysis_trace.npz', **arrays)
        np.savez_compressed(directory/'decision_geometry.npz', **geo)
        report = dict(mode=self.mechanism_mode, decisions=self.decision, episodes=mask.shape[1],
                      audit=self.audit, checks=dict(finite=True,intervention_verified=True),
                      geometric_threshold_m=THRESHOLDS[self.task],near_margin_m=.005,
                      triggered_episodes=int(mask.any(0).sum()),active_decisions=int(mask.sum()),
                      eligible_decisions=int((~geo['ever_success']).sum()),
                      first_trigger_step=[int(np.flatnonzero(mask[:,i])[0]*8) if mask[:,i].any() else None for i in range(mask.shape[1])],
                      capture_count=len(list((directory/'captures').glob('capture_*.pt'))) if self.capture_states else 0,
                      scope='Current geometric region, excluding already successful episodes; not contact or an additive stage contribution')
        (directory/'analysis_check.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
