import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def cpu_data(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_data(item) for item in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def json_data(value):
    if isinstance(value, torch.Tensor):
        return json_data(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return json_data(value.tolist())
    if isinstance(value, dict):
        return {str(key): json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_data(item) for item in value]
    if isinstance(value, np.generic):
        return json_data(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


class ACTEvalRecorder:
    def __init__(self, task, policy, snapshot_every=25, target_episodes=10):
        if snapshot_every < 1:
            raise ValueError('snapshot_every must be positive')
        if not hasattr(policy, 'model') or not hasattr(policy.model, 'get_action'):
            raise TypeError('ACT debug recording requires an ACT policy')
        self.policy = policy
        self.model = policy.model
        self.snapshot_every = snapshot_every
        self.root = task.save_root / 'debug'
        self.root.mkdir(parents=True, exist_ok=True)
        self.original_get_action = self.model.get_action
        self.model.get_action = self.capture_action
        self.episode = None
        self.report = {
            'status': 'running',
            'started_at': datetime.now(timezone.utc).isoformat(),
            'task': policy.task_name,
            'target_episodes': target_episodes,
            'distinct_seed_resets': True,
            'parallel_environments': 1,
            'scene_queries_enabled': bool(task.cfg.sim.enable_scene_query_support),
            'attachment_counts': {
                name: len(sensor.attachment.attachment_points_idx)
                for name, sensor in task._tactile_manager.tactiles.items()
            },
            'snapshot_every_actions': snapshot_every,
            'physics_dt': task.cfg.sim.dt,
            'decimation': task.cfg.decimation,
            'physics_steps_per_policy_action': task.cfg.decimation,
            'training_collection_save_frequency': task.cfg.save_frequency,
            'temporal_aggregation': self.model.temporal_agg,
            'chunk_size': self.model.num_queries,
            'camera_names': self.model.camera_names,
            'tactile_names': self.model.tactile_names,
            'policy_behavior_changed': False,
            'result_directory': task.save_root,
            'checkpoint_artifacts': {},
            'episodes': [],
            'excluded_errors': [],
        }
        self.write_report()

    def record_checkpoint(self, directory):
        directory = Path(directory)
        self.report['checkpoint_directory'] = directory.resolve()
        for name in ('policy_last.ckpt', 'dataset_stats.pkl', 'resolved_config.yml'):
            path = directory / name
            if path.is_file():
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                self.report['checkpoint_artifacts'][name] = digest.hexdigest()
        self.write_report()

    def start_episode(self, task, seed):
        if self.episode is not None:
            raise RuntimeError('Previous debug episode was not finalized')
        directory = self.root / f'seed-{seed}'
        directory.mkdir(parents=True, exist_ok=False)
        self.episode = {
            'seed': seed,
            'directory': directory,
            'stream': (directory / 'steps.jsonl').open('w', encoding='utf-8'),
            'started': time.perf_counter(),
            'records': [],
            'chunks': [],
            'chunk_timesteps': [],
            'last_observation': None,
        }
        observation = task._get_observations()
        torch.save(cpu_data(observation), directory / 'initial-observation.pt')
        self.episode['initial_qpos'] = observation['embodiment']['joint'][:self.policy.state_dim].detach().cpu().numpy().copy()
        self.episode['initial_actor_poses'] = json_data(observation['actor'])
        self.episode['initial_metadata'] = json_data(task.metadata)

    def before_step(self, task, observation):
        self.episode['before_qpos'] = observation['embodiment']['joint'][:self.policy.state_dim].detach().cpu().numpy().copy()
        if self.model.t % self.snapshot_every == 0:
            torch.save(cpu_data(observation), self.episode['directory'] / f'observation-{self.model.t:04d}.pt')

    def capture_action(self, observation=None):
        action = self.original_get_action(observation)
        if self.episode is not None:
            self.episode['action'] = np.asarray(action).reshape(-1).copy()
            self.episode['normalized_qpos'] = self.model.pre_process(observation['qpos']).copy()
            timestep = self.model.t - 1
            if timestep % self.model.query_frequency == 0:
                chunk = self.model.all_actions.detach().cpu().numpy()[0].copy()
                self.episode['chunks'].append(chunk)
                self.episode['chunk_timesteps'].append(timestep)
            if timestep % self.snapshot_every == 0:
                self.episode['input_summaries'] = {
                    name: {
                        'shape': list(observation[name].shape),
                        'min': observation[name].min().item(),
                        'max': observation[name].max().item(),
                        'mean': observation[name].mean().item(),
                        'std': observation[name].std().item(),
                        'finite': bool(torch.isfinite(observation[name]).all().item()),
                    }
                    for name in self.model.camera_names + self.model.tactile_names
                }
            else:
                self.episode['input_summaries'] = None
        return action

    def after_step(self, task):
        observation = task._get_observations()
        measured = observation['embodiment']['joint'][:self.policy.state_dim].detach().cpu().numpy().copy()
        action = self.episode['action']
        depths = {
            name: {'min_mm': stream['depth'].min().item(), 'mean_mm': stream['depth'].mean().item()}
            for name, stream in observation['tactile'].items()
        }
        record = {
            'policy_step': self.model.t - 1,
            'physics_step': task.step_count,
            'elapsed_seconds': time.perf_counter() - self.episode['started'],
            'qpos_before': self.episode['before_qpos'],
            'normalized_qpos': self.episode['normalized_qpos'],
            'action': action,
            'normalized_action': (action - self.model.stats['action_mean']) / self.model.stats['action_std'],
            'measured_qpos': measured,
            'action_minus_qpos': action - self.episode['before_qpos'],
            'tracking_error': measured - action,
            'finite': bool(np.isfinite(action).all() and np.isfinite(measured).all()),
            'tactile_depth': depths,
            'actor_poses': observation['actor'],
            'end_effector_pose': observation['embodiment'].get('ee'),
            'eval_success': bool(task.eval_success),
            'input_summaries': self.episode['input_summaries'],
        }
        if hasattr(task, 'can'):
            pose = task.can.get_pose()
            inhand = task._robot_manager.get_inhand_pose(task.can)
            rotation = pose.to_transformation_matrix()[:3, :3]
            record['task_metrics'] = {
                'can_height_m': float(pose.p[2]),
                'can_x_vertical_alignment': float(abs(rotation[2, 0])),
                'can_z_vertical_alignment': float(abs(rotation[2, 2])),
                'inhand_z_displacement_m': float(abs(inhand.p[2] - task.origin_inhand_pose.p[2])),
            }
        record = json_data(record)
        self.episode['records'].append(record)
        self.episode['stream'].write(json.dumps(record, allow_nan=False) + '\n')
        self.episode['stream'].flush()
        self.episode['last_observation'] = cpu_data(observation)

    def finish_episode(self, task, seed, result, error=None):
        if self.episode is None:
            self.report['excluded_errors'].append({'seed': seed, 'error': error})
            self.write_report()
            return
        episode = self.episode
        episode['stream'].close()
        if episode['last_observation'] is not None:
            torch.save(episode['last_observation'], episode['directory'] / 'final-observation.pt')
        records = episode['records']
        dimension = self.policy.state_dim
        arrays = {
            name: np.asarray([record[name] for record in records], dtype=np.float64).reshape(-1, dimension)
            for name in ('action', 'measured_qpos', 'qpos_before', 'normalized_qpos', 'tracking_error')
        }
        arrays['normalized_chunks'] = np.asarray(episode['chunks'], dtype=np.float32).reshape(-1, self.model.num_queries, dimension)
        arrays['chunk_timesteps'] = np.asarray(episode['chunk_timesteps'], dtype=np.int64)
        arrays['action_mean'] = self.model.stats['action_mean']
        arrays['action_std'] = self.model.stats['action_std']
        arrays['qpos_mean'] = self.model.stats['qpos_mean']
        arrays['qpos_std'] = self.model.stats['qpos_std']
        np.savez_compressed(episode['directory'] / 'trajectory.npz', **arrays)
        summary = {
            'seed': seed,
            'result': result,
            'valid_policy_episode': result in ('success', 'failed'),
            'success': result == 'success',
            'actions': len(records),
            'physics_steps': task.step_count,
            'elapsed_seconds': time.perf_counter() - episode['started'],
            'early_stop': bool(task.metadata.get('early_stop', False)),
            'termination': 'error' if result == 'error' else 'success' if result == 'success' else 'early_stop' if task.metadata.get('early_stop') else 'step_limit',
            'initial_qpos': episode['initial_qpos'],
            'initial_actor_poses': episode['initial_actor_poses'],
            'initial_metadata': episode['initial_metadata'],
            'metadata': task.metadata,
            'error': error,
            'all_actions_finite': all(record['finite'] for record in records),
            'directory': episode['directory'],
        }
        if records:
            summary['tracking_mae_per_joint'] = np.abs(arrays['tracking_error']).mean(0)
            summary['gripper_action_range_m'] = [arrays['action'][:, -1].min(), arrays['action'][:, -1].max()]
            summary['final_task_metrics'] = records[-1].get('task_metrics')
            summary['final_tactile_depth'] = records[-1]['tactile_depth']
        summary = json_data(summary)
        (episode['directory'] / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        self.report['episodes'].append(summary)
        self.episode = None
        self.write_report()

    def write_report(self):
        valid = [episode for episode in self.report['episodes'] if episode['valid_policy_episode']]
        self.report.update(
            completed_episodes=len(valid),
            successes=sum(episode['success'] for episode in valid),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        temporary = self.root / 'summary.json.tmp'
        temporary.write_text(json.dumps(json_data(self.report), indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(self.root / 'summary.json')
        lines = [
            f"# {self.report['task']} 调试评估（目标 {self.report['target_episodes']} 次）",
            '',
            f"- 状态：{self.report['status']}；成功 / 完成：{self.report['successes']}/{len(valid)}；目标：{self.report['target_episodes']}。",
            '- 同一任务，不同 seed 的随机初始场景；单环境顺序 reset，不是十种不同任务。',
            f"- 场景查询：{self.report['scene_queries_enabled']}；触觉绑定点：{self.report['attachment_counts']}。",
            '- 原 checkpoint、图像处理、时间聚合和动作步长不变；异常不计为策略失败。',
            '',
            '| Seed | 结果 | 动作数 | 终止原因 |',
            '| --- | --- | --- | --- |',
        ]
        lines.extend(f"| {episode['seed']} | {episode['result']} | {episode['actions']} | {episode['termination']} |" for episode in self.report['episodes'])
        lines.extend([
            '',
            '## 调试数据',
            '- 每个 seed：steps.jsonl、trajectory.npz、summary.json，以及初始/定期/结束原始观测 .pt。',
            '- JSONL 逐步 flush：关节状态、归一化状态、动作、跟踪误差、触觉深度、物体/末端姿态、任务指标。',
            '- NPZ：每次查询的完整 50 步预测 chunk、查询时刻、动作与实测关节、normalizer。',
            '- .pt 保留原始 RGB、触觉、关节和物体数据；周期快照对应执行动作之前。',
            '- 视频和标准评估 metadata 位于上级结果目录。',
        ])
        (self.root / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def close(self, results):
        self.model.get_action = self.original_get_action
        self.report['status'] = 'completed' if results['test_num'] == self.report['target_episodes'] else 'incomplete'
        self.report['evaluator_results'] = results
        self.write_report()
