import numpy as np
import torch
from types import SimpleNamespace
from test_stage2_l1 import policy
from test_stage2_policy import make_batch
from adavip.manifeel.l1_mechanism_capture import MechanismProbe

def test_geometric_masks_exclude_previous_success_and_boundary(tmp_path):
    model=policy().eval()
    task=SimpleNamespace(keypoints_plug=torch.tensor([[[.023,0,0]],[[.1,0,0]]]),keypoints_socket=torch.zeros(2,1,3))
    for k in ('plug_pos','socket_pos','plug_quat','socket_quat','fingertip_midpoint_pos'): setattr(task,k,torch.zeros(2,3))
    recorder=SimpleNamespace(env=SimpleNamespace(envs=task),success=[])
    np.savez(tmp_path/'cal.npz',utility_mean=np.ones(9,np.float32),film_mean=np.ones((5,512),np.float32))
    probe=MechanismProbe(model,'utility_mean_near',tmp_path/'cal.npz','nut_bolt_assembly',tmp_path,[recorder])
    assert probe._geometry()['active'].tolist()==[True,False]
    recorder.success=[np.array([True,False])]
    assert probe._geometry()['active'].tolist()==[False,False]
    probe.scope='far'
    assert probe._geometry()['active'].tolist()==[False,True]

def test_partial_utility_and_film_routes(tmp_path):
    for mode in ('utility_mean_near','film_mean_far'):
        model=policy().eval()
        np.savez(tmp_path/'cal.npz',utility_mean=np.ones(9,np.float32),film_mean=np.ones((5,512),np.float32))
        probe=MechanismProbe(model,mode,tmp_path/'cal.npz','nut_bolt_assembly',tmp_path,[])
        probe.active_mask=torch.tensor([True,False])
        with torch.no_grad(): model.encode_stage2(make_batch()['obs'])
        tr=probe.batches[0]
        if mode.startswith('utility'):
            np.testing.assert_array_equal(tr['utility_film_applied'][0],np.ones(9))
            np.testing.assert_array_equal(tr['utility_film_applied'][1],tr['utility_raw'][1])
        else:
            np.testing.assert_array_equal(tr['film_applied'][0],np.ones((5,512)))
            np.testing.assert_array_equal(tr['film_applied'][1],tr['film_raw'][1])
