import json
from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
summary_path = next(folder.glob('success_rates*.json'))
summary = json.loads(summary_path.read_text())
result = summary['results']['libero_object_task0']
episode = result['episodes'][0]
trace_path = folder/result['step_trace']['path']
rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
assert len(rows)==episode['env_steps']
assert [r['env_step_index'] for r in rows]==list(range(len(rows)))
actions = np.asarray([r['action_executed'] for r in rows], dtype=np.float32)
left = np.asarray([r['fL_meas_local_raw'] for r in rows], dtype=np.float32)
right = np.asarray([r['fR_meas_local_raw'] for r in rows], dtype=np.float32)
pred_left = np.asarray([r['fL_pred_local'] for r in rows], dtype=np.float32)
pred_right = np.asarray([r['fR_pred_local'] for r in rows], dtype=np.float32)
assert actions.shape==(len(rows),13) and np.isfinite(actions).all()
assert left.shape==right.shape==(len(rows),3) and np.isfinite(left).all() and np.isfinite(right).all()
step_wall = np.asarray([r['env_step_wall_s'] for r in rows])
chunks = {}
for r in rows:chunks.setdefault(r['inference_chunk_index'],r['inference_wall_s'])
infer_times = np.asarray(list(chunks.values()))
meas_sum = np.abs(left[:,2])+np.abs(right[:,2])
pred_sum = np.abs(pred_left[:,2])+np.abs(pred_right[:,2])
valid = np.asarray([r['reward_force_valid_step'] for r in rows],dtype=bool)
raw_reward = np.asarray([r['reward_squeeze_meas_raw'] for r in rows],dtype=np.float64)
target_eff = np.asarray([r['effective_squeeze_target_n'] for r in rows],dtype=np.float64)
video_path = Path(episode['video']['path'])
cap=cv2.VideoCapture(str(video_path))
width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frames,nonblack=0,True
while True:
    ok,frame=cap.read()
    if not ok:break
    if frames==0:cv2.imwrite(str(folder/'first_frame.jpg'),frame)
    if frames==len(rows)-1:cv2.imwrite(str(folder/'last_frame.jpg'),frame)
    frames+=1;nonblack &= bool(np.isfinite(frame).all() and frame.max()>0)
cap.release()
assert frames==episode['env_steps'] and nonblack
np.savez_compressed(folder/'rollout_arrays.npz',actions_13d=actions,left_force_raw_N=left,right_force_raw_N=right,
                    left_force_pred_N=pred_left,right_force_pred_N=pred_right,reward_valid=valid,
                    measured_squeeze_raw_N=raw_reward,effective_target_N=target_eff,
                    env_step_wall_s=step_wall,inference_wall_s=infer_times)
np.savetxt(folder/'force_action_trace.csv',np.column_stack([np.arange(len(rows)),actions,left,right,meas_sum,pred_sum,target_eff,valid.astype(int)]),
           delimiter=',',header='step,'+','.join(f'action_{i}' for i in range(13))+',Lx_raw,Ly_raw,Lz_raw,Rx_raw,Ry_raw,Rz_raw,measured_abs_z_sum,predicted_abs_z_sum,effective_squeeze_target,reward_valid',comments='')
fig,axes=plt.subplots(4,1,figsize=(13,11),sharex=True)
for side,raw,pred,ax in [('Left',left,pred_left,axes[0]),('Right',right,pred_right,axes[1])]:
    for i,label in enumerate('xyz'):ax.plot(raw[:,i],label=label)
    ax.plot(pred[:,2],ls='--',color='black',alpha=.5,label='pred z')
    ax.set_ylabel(side+' force (N)');ax.legend(ncol=4);ax.grid(alpha=.25)
axes[2].plot(meas_sum,label='raw measured |Lz|+|Rz|');axes[2].plot(pred_sum,label='raw model |Lz|+|Rz|')
axes[2].plot(target_eff,label='controller effective target',alpha=.7)
axes[2].set_ylabel('Squeeze (N)');axes[2].legend();axes[2].grid(alpha=.25)
for field,label in [('gripper_pred_m','model'),('gripper_cmd_m','command'),('gripper_meas_m','actual')]:
    axes[3].plot([r[field] for r in rows],label=label)
axes[3].set_ylabel('Gripper joint (m)');axes[3].set_xlabel('Control step');axes[3].legend();axes[3].grid(alpha=.25)
fig.suptitle(f'{folder.name}: task0 / {episode["end_reason"]} / {len(rows)} steps')
fig.tight_layout();fig.savefig(folder/'force_curves.png',dpi=160);plt.close(fig)
validation={
    'label':folder.name,'episode_completed':result['status']=='completed' and result['metrics_status']=='complete',
    'success':episode['success'],'end_reason':episode['end_reason'],'env_steps':episode['env_steps'],
    'inference_chunks':episode['inference_chunks'],'effective_max_chunks':result['max_inference_steps'],
    'episode_wall_s':episode['episode_wall_s'],'runner_wall_s_including_init':result['execution_time'],
    'simulation_steps_per_s':float(len(rows)/step_wall.sum()),
    'effective_episode_steps_per_s':len(rows)/episode['episode_wall_s'],
    'inference_latency_s':{'min':float(infer_times.min()),'mean':float(infer_times.mean()),'median':float(np.median(infer_times)),'p95':float(np.quantile(infer_times,.95)),'max':float(infer_times.max())},
    'all_actions_finite':True,'all_forces_finite':True,'raw_action_shape':list(actions.shape),
    'measured_abs_z_sum_mean_all_steps_N':float(meas_sum.mean()),'measured_abs_z_sum_peak_N':float(meas_sum.max()),
    'predicted_abs_z_sum_mean_all_steps_N':float(pred_sum.mean()),
    'reward_valid_mean_raw_squeeze_N':float(raw_reward[valid].mean()) if valid.any() else None,
    'reward_valid_steps':int(valid.sum()),'reported_smoothed_mean_grip_N':episode['squeeze_avg_meas'],
    'trace_status':episode['trace_status'],'video_status':episode['video']['status'],
    'video':{'path':str(video_path),'decoded_frames':frames,'width':width,'height':height,'finite_nonblack':nonblack},
    'summary':str(summary_path),'trace':str(trace_path),
}
(folder/'validation.json').write_text(json.dumps(validation,indent=2))
print(json.dumps(validation,indent=2))
