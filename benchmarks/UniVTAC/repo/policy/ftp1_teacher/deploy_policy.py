"""Original FTP-1 Teacher with the same full-input rollout protocol as Stage2."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

SOURCE = Path(os.environ.get(
    "FTP1_EVAL_SOURCE", str(Path(__file__).resolve().parents[2] / ".runtime/eval_ftp1.py")))
if not SOURCE.is_file():
    raise FileNotFoundError(
        f"Native FTP-1 evaluation adapter missing: {SOURCE}; set FTP1_EVAL_SOURCE "
        "to the retained eval_ftp1.py used by the evaluation protocol.")
sys.path.insert(0, str(SOURCE.parent))
spec = importlib.util.spec_from_file_location('native_ftp1_eval', SOURCE)
native = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native
spec.loader.exec_module(native)


class Policy:
    def __init__(self, args):
        self.output = Path(os.environ.get('FTP1_DIAGNOSTIC_DIR', args['diagnostic_dir']))
        self.output.mkdir(parents=True, exist_ok=True)
        self.task_name = args['task_name']
        self.model_device = os.environ.get('FTP1_MODEL_DEVICE', args['device'])
        self.stats = dict(task=self.task_name, checkpoint=args['checkpoint_dir'], device=self.model_device,
                          action_rep='mix', state_slots=[9, 16, 44], native_horizon=32,
                          temporal_ensemble=True, chunk_first_n=20, first_executable_slot=1,
                          camera_color_order='BGR matching Stage2 training', cameras='head+wrist',
                          all_actions_finite=True, all_observations_finite=True,
                          actions=0, inference_calls=0, inference_latency_s=[])
        self.rtac = native.FTP1ChunkPolicy(
            checkpoint_dir=args['checkpoint_dir'], domain_name=args['domain_name'],
            device=self.model_device, num_inference_steps=10, tactile_key='right_tactile_gripper',
            tactile_sensor='GelSightMini', mapping=native.ActionMapping(), chunk_first_n=20,
            action_rep='mix', use_temporal_ensemble=True,
        )
        model = self.rtac.wrapper.model
        model.requires_grad_(False).eval()
        assert not hasattr(model, 'uvip')
        assert not any(name.endswith(('.lora_a', '.lora_b')) for name, _ in model.named_parameters())
        self.stats.update(model_kind='original_ftp1_teacher', uvip_attached=False,
                          action_lora_attached=False, stage2_checkpoint=None, teacher_step=19999)
        self.rtac._use_wrist_camera = lambda: True
        self.rtac.set_task(self.task_name)
        print('[FTP1-TEACHER-LOADED]', json.dumps(self.stats), flush=True)
        assert self.rtac.use_tactile_input
        assert self.rtac.state_dim == self.rtac.action_dim == 120
        self.stats['model_parameter_devices'] = sorted({str(p.device) for p in self.rtac.wrapper.model.parameters()})
        assert self.stats['model_parameter_devices'] == [self.model_device]
        paligemma = self.rtac.wrapper.model.paligemma_with_expert.paligemma
        embed = paligemma.model.language_model.embed_tokens.weight
        output_embed = paligemma.lm_head.weight
        self.stats['language_embedding_tied_to_loaded_lm_head'] = embed.data_ptr() == output_embed.data_ptr()
        assert self.stats['language_embedding_tied_to_loaded_lm_head'], 'Unloaded language embedding is not tied to checkpoint lm_head'
        original = self.rtac.wrapper.infer

        def record_inference(**kwargs):
            kwargs['images'] = {k: np.ascontiguousarray(v[..., ::-1]) for k,v in kwargs['images'].items()}
            kwargs['tactiles'] = {k: np.ascontiguousarray(v[..., ::-1]) for k,v in kwargs['tactiles'].items()}
            expected_cameras = 2 if self.rtac._use_wrist_camera() else 1
            assert len(kwargs['images']) == expected_cameras, 'Native task camera selection mismatch'
            assert kwargs['state'].shape == (1, 120)
            assert kwargs['tactiles']['right_tactile_gripper'].shape == (1, 2, 224, 224, 3)
            arrays = dict(kwargs['images'], state=kwargs['state'], tactile=kwargs['tactiles']['right_tactile_gripper'])
            for key, value in arrays.items():
                assert np.isfinite(value).all(), f'Nonfinite {key}'
                if key not in ('state',):
                    assert np.ptp(value) > 0, f'Blank image {key}'
            self.stats['input_shapes'] = {k: list(v.shape) for k, v in arrays.items()}
            self.stats['input_dtypes'] = {k: str(v.dtype) for k, v in arrays.items()}
            first = self.stats['inference_calls'] == 0
            if first:
                np.savez_compressed(self.output / 'first_model_inputs.npz', **arrays)
                self.stats['prompt'] = kwargs['prompt']
                tokens, mask = self.rtac.wrapper.tokenizer.tokenize(kwargs['prompt'])
                self.stats['language_token_shape'] = list(tokens.shape)
                self.stats['language_valid_tokens'] = int(mask.sum())
            t = time.perf_counter()
            chunk = original(**kwargs)
            torch.cuda.synchronize(self.model_device)
            latency = time.perf_counter() - t
            assert chunk.shape == (32, 120) and np.isfinite(chunk).all(), f'Invalid model chunk {chunk.shape}'
            self.stats['inference_calls'] += 1
            self.stats['inference_latency_s'].append(latency)
            if first:
                np.save(self.output / 'first_raw_chunk.npy', chunk)
                print('[FTP1-TEACHER-INPUT]', json.dumps(self.stats), flush=True)
            return chunk

        self.rtac.wrapper.infer = record_inference
        self._save()

    def _save(self):
        self.stats['torch_peak_allocated_mib'] = torch.cuda.max_memory_allocated(self.model_device) / 2**20
        self.stats['torch_peak_reserved_mib'] = torch.cuda.max_memory_reserved(self.model_device) / 2**20
        temporary = self.output / 'policy_validation.tmp'
        temporary.write_text(json.dumps(self.stats, indent=2))
        temporary.replace(self.output / 'policy_validation.json')

    @torch.no_grad()
    def eval(self, task, observation):
        action = self.rtac.act(observation, str(task.instruction))
        assert action.shape == (8,) and np.isfinite(action).all()
        self.stats['actions'] += 1
        self.stats['last_action'] = action.tolist()
        if self.stats['actions'] == 1 or self.stats['actions'] % 10 == 0:
            self._save()
            print('[FTP1-TEACHER-STEP]', self.task_name, self.stats['actions'], flush=True)
        task.take_action(torch.as_tensor(action, dtype=torch.float32, device=task.device), action_type='qpos')

    def reset(self):
        self.rtac.reset()

    def set_evaluation_seed(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.stats['policy_seed'] = seed

    def close(self):
        self._save()
