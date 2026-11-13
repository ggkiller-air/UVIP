import json
from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
data = np.load(folder/'observations.npz')
report = json.loads((folder/'report.json').read_text())
forces = data['forces_local_lr']
stages = data['stages']
neutral = stages == 'neutral'
grasp = stages == 'grasp'
release = stages == 'release'
force_norm = np.linalg.norm(forces, axis=-1)
markers = {side: np.linalg.norm(data[f'marker_{side}'][:, 1]-data[f'marker_{side}'][:, 0], axis=-1).max(axis=-1)
           for side in ['left', 'right']}
validation = {
    'steps_completed': len(stages), 'neutral_frames': int(neutral.sum()),
    'all_arrays_finite': all(np.isfinite(data[k]).all() for k in data.files if data[k].dtype.kind in 'fci'),
    'left_peak_N': float(force_norm[:, 0].max()), 'right_peak_N': float(force_norm[:, 1].max()),
    'neutral_peak_N': force_norm[neutral].max(axis=0).tolist(),
    'grasp_peak_N': force_norm[grasp].max(axis=0).tolist(),
    'release_last20_peak_N': force_norm[release][-20:].max(axis=0).tolist(),
    'marker_peak_displacement_px': {k: float(v.max()) for k,v in markers.items()},
    'marker_grasp_displacement_px': {k: float(v[grasp].max()) for k,v in markers.items()},
    'marker_neutral_displacement_px': {k: float(v[neutral].max()) for k,v in markers.items()},
    'steps_per_s_including_capture': report['steps_per_s'],
    'simulation_steps_per_s': report['sim_steps_per_s_excluding_first'],
    'init_and_first_render_wall_s': report['init_and_first_render_wall_s'],
    'videos': {}, 'camera_frames_advance': {}, 'camera_rgb_finite_nonblack': {},
}
for name in ['agentview_cam', 'eye_in_hand_cam']:
    frame_ids = np.asarray(report['camera_frame_counts'][name])
    validation['camera_frames_advance'][name] = bool(np.all(np.diff(frame_ids) > 0))
    stat = np.asarray(report['camera_stats'][name])
    validation['camera_rgb_finite_nonblack'][name] = bool(np.isfinite(stat).all() and np.all(stat[:,2] > 0))
for path in sorted(folder.glob('*.mp4')):
    cap = cv2.VideoCapture(str(path))
    n, finite_nonblack = 0, True
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    while True:
        ok, frame = cap.read()
        if not ok: break
        n += 1
        finite_nonblack &= bool(np.isfinite(frame).all() and frame.max()>0)
    cap.release()
    validation['videos'][path.name] = {'decoded_frames': n, 'width': width, 'height': height, 'finite_nonblack': finite_nonblack}
validation['passed'] = bool(
    len(stages)==340 and neutral.sum()==100 and validation['all_arrays_finite']
    and np.all(force_norm[grasp].max(axis=0)>1.0)
    and np.all(force_norm[release][-20:].max(axis=0)<0.5)
    and all(v[grasp].max()>0.1 for v in markers.values())
    and all(validation['camera_frames_advance'].values())
    and all(validation['camera_rgb_finite_nonblack'].values())
    and all(v['decoded_frames']==340 and v['finite_nonblack'] for v in validation['videos'].values())
    and len(validation['videos'])==4)
fig, axes = plt.subplots(3,1,figsize=(12,9),sharex=True)
for side, ax in enumerate(axes[:2]):
    for axis, label in enumerate('xyz'): ax.plot(forces[:,side,axis],label=label)
    ax.set_ylabel(('Left' if side==0 else 'Right')+' force (N)');ax.legend(ncol=3);ax.grid(alpha=.25)
for side, arr in markers.items():axes[2].plot(arr,label=side)
axes[2].set_ylabel('Max marker displacement (px)');axes[2].set_xlabel('Control step');axes[2].legend();axes[2].grid(alpha=.25)
for ax in axes:
    ax.axvspan(220,280,color='orange',alpha=.12)
    ax.axvline(100,color='gray',ls=':');ax.axvline(280,color='gray',ls=':')
fig.suptitle('Single-environment sensor validation: neutral, approach, grasp, release')
fig.tight_layout();fig.savefig(folder/'force_marker_curves.png',dpi=160);plt.close(fig)
np.savetxt(folder/'forces_local_lr.csv',np.column_stack([np.arange(len(forces)),forces.reshape(len(forces),6)]),delimiter=',',header='step,Lx,Ly,Lz,Rx,Ry,Rz',comments='')
(folder/'validation.json').write_text(json.dumps(validation,indent=2))
print(json.dumps(validation,indent=2))
