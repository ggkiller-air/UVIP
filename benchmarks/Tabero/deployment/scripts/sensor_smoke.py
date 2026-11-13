"""Bounded neutral13D smoke followed by a controlled grasp/release, without a policy."""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import time

faulthandler.enable()
faulthandler.dump_traceback_later(180, repeat=True)
ROOT = Path('/root/Project/UVIP/benchmarks/Tabero/deployment')
sys.path.insert(0, str(ROOT / 'Tabero'))
os.environ['TASK_SUITE'] = 'libero_object'
os.environ['TASK_ID'] = '0'
START = time.monotonic()
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/sensor_smoke')
parser.add_argument('--contact-profile', choices=['finger', 'case', 'gelpad'], default='case')
parser.add_argument('--probe-forces', action='store_true')
parser.add_argument('--grasp-z-offset', type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
launcher = AppLauncher(args)
app = launcher.app
print('SMOKE_APP_READY', time.monotonic()-START, flush=True)

import carb.settings
import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab.utils.datasets import HDF5DatasetFileHandler
from isaaclab.utils.math import axis_angle_from_quat, subtract_frame_transforms
import tac_manip

args.out.mkdir(parents=True, exist_ok=True)
cfg = parse_env_cfg('Isaac-Libero-Franka-Hybrid-Tactile-v0', device='cuda:0', num_envs=1)
cfg.env_name = 'Isaac-Libero-Franka-Hybrid-Tactile-v0'
cfg.observations.policy.concatenate_terms = False
cfg.episode_length_s = 600
cfg.sim.physx.enable_ccd = True
from isaaclab.sensors import ContactSensorCfg
cfg.scene.contact_gripper.prim_path = '{ENV_REGEX_NS}/Robot/'+{
    'finger': 'panda_.*finger', 'case': 'gelsight_mini_case_.*', 'gelpad': 'gelpad_.*'
}[args.contact_profile]
if args.probe_forces:
    for probe_name, expression in [('case', 'gelsight_mini_case_.*'), ('gelpad', 'gelpad_.*')]:
        setattr(cfg.scene, 'probe_'+probe_name, ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/'+expression, update_period=0.0, history_length=1))
for key in list(vars(cfg.terminations)):
    if not key.startswith('_'):
        setattr(cfg.terminations, key, None)
env = gym.make(cfg.env_name, cfg=cfg).unwrapped
obs, _ = env.reset()
hdf5 = next((ROOT/'Tabero/benchmarks/datasets/libero/assembled_hdf5').glob('libero_object_task0_*.hdf5'))
ds = HDF5DatasetFileHandler()
ds.open(str(hdf5))
names = list(ds.get_episode_names())
episode = ds.load_episode(names[0], env.device)
print('INITIAL_STATE', str(hdf5), names[0], 'actions_shape', episode.data.get('actions', torch.empty(0)).shape, flush=True)
if 'initial_state' in episode.data:
    env.reset_to(episode.get_initial_state(), torch.tensor([0], device=env.device), is_relative=True)
    obs = env.observation_manager.compute()
ds.close()
settings = carb.settings.get_settings()
report = {
    'pid': os.getpid(), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    'profile': f'sim50_lab22_{args.contact_profile}_k{cfg.actions.arm_action.squeeze_ff_k_load_z}',
    'config_contact_prim': cfg.scene.contact_gripper.prim_path,
    'contact_bodies': list(env.scene['contact_gripper'].body_names),
    'squeeze_ff_k_load_z': cfg.actions.arm_action.squeeze_ff_k_load_z,
    'action_shape': list(env.action_space.shape), 'dataset': str(hdf5), 'initial_episode': names[0],
    'sensor_prims': {key: env.scene[key].cfg.prim_path for key in
                     ['agentview_cam', 'eye_in_hand_cam', 'gsmini_left', 'gsmini_right', 'contact_gripper']},
    'kit_settings': {key: settings.get(key) for key in
                      ['/renderer/activeGpu', '/renderer/multiGpu/enabled', '/physics/cudaDevice']},
    'init_and_first_render_wall_s': time.monotonic()-START,
}
import ctypes
import uuid
cuda_driver = ctypes.CDLL('libcuda.so.1')
assert cuda_driver.cuInit(0) == 0
cuda_uuid = (ctypes.c_ubyte*16)()
assert cuda_driver.cuDeviceGetUuid(ctypes.byref(cuda_uuid), 0) == 0
report['physics_cuda_uuid'] = 'GPU-'+str(uuid.UUID(bytes=bytes(cuda_uuid)))
assert report['physics_cuda_uuid'] == 'GPU-84418552-40f6-fc3e-3048-4dcd949729a0'
import omni.usd
from pxr import UsdPhysics
report['rigid_body_prims'] = [str(prim.GetPath()) for prim in omni.usd.get_context().get_stage().Traverse()
                              if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
assert env.action_space.shape[-1] == 13, report

def cpu(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

eef = obs['policy']['eef_pose'].clone()
initial_pos = eef[:, :3].clone()
initial_aa = axis_angle_from_quat(eef[:, 3:7])
initial_grip = float(obs['policy']['gripper_pos'][0, 0])
robot = env.scene['robot']
obj = env.scene['alphabet_soup_1']
obj_pos, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, obj.data.root_pos_w)
target_pos = obj_pos.clone()
target_pos[:, 2] += args.grasp_z_offset
above_pos = target_pos.clone()
above_pos[:, 2] += 0.16
report['initial_eef'] = cpu(eef).tolist()
report['object_pos_base'] = cpu(obj_pos).tolist()
report['grasp_target_base'] = cpu(target_pos).tolist()
(args.out/'configuration.json').write_text(json.dumps(report, indent=2))
faulthandler.cancel_dump_traceback_later()
forces, marker_left, marker_right, actions, states, timestamps, labels = [], [], [], [], [], [], []
probe_forces = {'case': [], 'gelpad': []} if args.probe_forces else {}
object_states, gripper_states = [], []
object_contact_forces = []
step_durations = []
camera_stats = {key: [] for key in ['agentview_cam', 'eye_in_hand_cam']}
camera_frame_counts = {key: [] for key in camera_stats}
writers = {key: imageio.get_writer(str(args.out/f'{key}.mp4'), fps=20) for key in
           ['agentview_cam', 'eye_in_hand_cam', 'tactile_left', 'tactile_right']}
for key in writers:
    (args.out/key).mkdir(exist_ok=True)
stable_start = time.monotonic()
try:
    for step in range(340):
        if step in (0, 100):
            (ROOT/'logs/phase.txt').write_text(args.out.name+('_neutral' if step == 0 else '_grasp'))
        action = torch.zeros((1, 13), device=env.device)
        action[:, 3:6] = initial_aa
        action[:, 6] = initial_grip
        if step < 100:
            stage = 'neutral'
            action[:, :3] = initial_pos
        elif step < 160:
            stage = 'approach'
            alpha = (step-99)/60
            action[:, :3] = initial_pos*(1-alpha)+above_pos*alpha
            action[:, 6] = 0.04
        elif step < 220:
            stage = 'descend'
            alpha = (step-159)/60
            action[:, :3] = above_pos*(1-alpha)+target_pos*alpha
            action[:, 6] = 0.04
        elif step < 280:
            stage = 'grasp'
            action[:, :3] = target_pos
            action[:, 6] = 0.0
            action[:, 9] = 5.0
            action[:, 12] = 5.0
        else:
            stage = 'release'
            action[:, :3] = target_pos
            action[:, 6] = 0.04
        step_start = time.monotonic()
        obs, _, _, _, _ = env.step(action)
        step_durations.append(time.monotonic()-step_start)
        policy_obs = obs['policy']
        for key, value in policy_obs.items():
            assert np.isfinite(cpu(value)).all(), f'nonfinite observation {key} step {step}'
        force = cpu(policy_obs['gripper_net_force'])[0, -1]
        forces.append(force.copy())
        object_states.append(cpu(obj.data.root_pos_w)[0].copy())
        gripper_states.append(cpu(robot.data.joint_pos)[0, -2:].copy())
        filtered_force = env.scene['contact_grasp_alphabet_soup_1'].data.force_matrix_w
        if filtered_force is not None:
            object_contact_forces.append(cpu(filtered_force)[0].copy())
        for probe_name in probe_forces:
            probe_forces[probe_name].append(cpu(env.scene['probe_'+probe_name].data.net_forces_w)[0].copy())
        actions.append(cpu(action)[0])
        states.append(cpu(policy_obs['eef_pose'])[0])
        labels.append(stage)
        timestamps.append(time.monotonic()-stable_start)
        for side, name in [('left', 'gsmini_left'), ('right', 'gsmini_right')]:
            data = env.scene[name].data.output
            marker = cpu(data['marker_motion'])[0].copy()
            assert np.isfinite(marker).all(), (side, step)
            (marker_left if side=='left' else marker_right).append(marker)
            img = cpu(data['tactile_rgb'])[0, :, :, :3]
            assert np.isfinite(img).all() and img.max() > 0, (side, step, 'tactile RGB invalid')
            if img.dtype != np.uint8:
                img = np.clip(img*255 if img.max() <= 1 else img, 0, 255).astype(np.uint8)
            writers[f'tactile_{side}'].append_data(img)
            if step < 100 or step % 10 == 0:
                imageio.imwrite(args.out/f'tactile_{side}'/f'{step:04d}.png', img)
        for name in camera_stats:
            img = cpu(env.scene[name].data.output['rgb'])[0, :, :, :3]
            assert np.isfinite(img).all() and img.max() > 0, (name, step, 'nonfinite/allblack')
            resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            assert resized.shape == (224, 224, 3)
            camera_stats[name].append([float(resized.mean()), float(resized.std()), float(resized.max())])
            camera_frame_counts[name].append(int(cpu(env.scene[name].frame).reshape(-1)[0]))
            writers[name].append_data(resized)
            if step < 100 or step % 10 == 0:
                imageio.imwrite(args.out/name/f'{step:04d}.png', resized)
        if step == 99:
            marker_reference = np.concatenate([marker_left[0][0], marker_right[0][0]], axis=0)
            marker_hist = np.stack([
                np.concatenate([left[1], right[1]], axis=0)
                for left, right in zip(marker_left[-8:], marker_right[-8:])])
            pose = policy_obs['eef_pose']
            state = torch.cat([pose[:, :3], axis_angle_from_quat(pose[:, 3:7]),
                               policy_obs['gripper_pos'][:, :1]], dim=-1)
            np.savez_compressed(
                args.out/'request_real.npz', state=cpu(state)[0],
                image=cv2.resize(cpu(env.scene['agentview_cam'].data.output['rgb'])[0, :, :, :3], (224, 224)),
                wrist_image=cv2.resize(cpu(env.scene['eye_in_hand_cam'].data.output['rgb'])[0, :, :, :3], (224, 224)),
                tactile_marker_motion=np.concatenate([marker_reference[None], marker_hist], axis=0),
                tactile_gripper_force=np.asarray(forces[-8:]).reshape(8, 6),
            )
        if step % 10 == 0:
            print('SMOKE_STEP', step, stage, 'force', force.tolist(), 'elapsed', timestamps[-1], flush=True)
finally:
    for writer in writers.values():
        writer.close()
    np.savez_compressed(args.out/'observations.npz', forces_local_lr=np.asarray(forces),
                        marker_left=np.asarray(marker_left), marker_right=np.asarray(marker_right),
                        actions=np.asarray(actions), eef_states=np.asarray(states),
                        wall_s=np.asarray(timestamps), stages=np.asarray(labels),
                        object_pos_w=np.asarray(object_states), gripper_joint_pos=np.asarray(gripper_states),
                        object_filtered_contact_forces_w=np.asarray(object_contact_forces),
                        **{f'probe_{key}_forces_w': np.asarray(values) for key, values in probe_forces.items()})
    report['steps_completed'] = len(forces)
    report['stable_wall_s'] = time.monotonic()-stable_start
    report['steps_per_s'] = len(forces)/report['stable_wall_s']
    report['first_step_wall_s'] = step_durations[0] if step_durations else None
    report['sim_step_durations_s'] = step_durations
    report['sim_steps_per_s_excluding_first'] = (len(step_durations)-1)/sum(step_durations[1:]) if len(step_durations)>1 else None
    report['camera_stats'] = camera_stats
    report['camera_frame_counts'] = camera_frame_counts
    (args.out/'report.json').write_text(json.dumps(report, indent=2))
print('SMOKE_COMPLETE', report['steps_completed'], report['steps_per_s'], flush=True)
if os.environ.get('TABERO_FAST_EXIT') == '1':
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
app.close()
