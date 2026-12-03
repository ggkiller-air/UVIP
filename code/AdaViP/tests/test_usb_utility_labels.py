"""Independent checks for native per-window masking, noise pairing and K64 weighting."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from diffusers import DDPMScheduler

from adavip.manifeel.usb_dropout import USBDropoutEncoder, USBDropoutPolicy
from adavip.manifeel.usb_utility_labels import aggregate, complete_index, conditionings, score, shared_draws
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy


def model_and_batch(camera='wrist', action_dim=6, tactile='right_tactile_camera_taxim'):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    shape = {'obs': {key: {'shape': [3, 4, 4], 'type': 'rgb'}
                     for key in (camera, tactile)}, 'action': {'shape': [action_dim]}}
    shape['obs']['state'] = {'shape': [7], 'type': 'low_dim'}
    encoder = USBDropoutEncoder(shape, nn.Sequential(nn.Conv2d(3, 512, 1),
                                nn.AdaptiveAvgPool2d(1), nn.Flatten()))
    policy = USBDropoutPolicy(shape_meta=shape, obs_encoder=encoder,
                noise_scheduler=DDPMScheduler(num_train_timesteps=100, prediction_type='epsilon'),
                horizon=16, n_action_steps=8, n_obs_steps=2, diffusion_step_embed_dim=8,
                down_dims=[8, 16], kernel_size=3, n_groups=4, dropout_probability=.2)
    normalizer = LinearNormalizer()
    for key in (*shape['obs'], 'action'):
        normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    policy.set_normalizer(normalizer)
    policy.eval().requires_grad_(False)
    batch = {'obs': {k: torch.randn(2, 2, *v['shape']) for k,v in shape['obs'].items()},
             'action': torch.randn(2, 16, action_dim)}
    return policy, batch


def test_explicit_modalities_match_native_masks_and_both_frames():
    policy, batch = model_and_batch()
    conditions = conditionings(policy, batch['obs'])
    flat = {k: v.flatten(0, 1) for k,v in batch['obs'].items()}
    for c,name in enumerate(('full', 'wrist', 'right_tactile_camera_taxim')):
        policy.obs_encoder.presence = policy.condition_presence[policy.condition_names.index(name)].expand(4, -1)
        expected = policy.obs_encoder(flat).reshape(2, -1)
        policy.obs_encoder.presence = None
        torch.testing.assert_close(conditions[c], expected, rtol=0, atol=0)
        torch.testing.assert_close(conditions[c].reshape(2, 2, 1031)[:, :, -7:], batch['obs']['state'])
    changed = {key: value.clone() for key,value in batch['obs'].items()}
    changed['wrist'] += 100
    torch.testing.assert_close(conditionings(policy, changed)[1], conditions[1], rtol=0, atol=0)


def test_individual_losses_match_native_and_do_not_depend_on_batch():
    policy, batch = model_and_batch()
    conditions = conditionings(policy, batch['obs'])
    torch.manual_seed(91)
    noise = torch.randn(2, 16, 6)
    steps = torch.randint(0, 100, (2,))
    values = score(policy, batch, conditions, steps.numpy()[:,None], noise.numpy()[:,None], chunk=2)
    slow = score(policy, batch, conditions, steps.numpy()[:,None], noise.numpy()[:,None], chunk=1)
    np.testing.assert_allclose(values, slow, rtol=5e-5, atol=1e-7)
    assert values[0, 0, 0] != values[1, 0, 0]
    for c,name in enumerate(('full', 'wrist', 'right_tactile_camera_taxim')):
        torch.manual_seed(91)
        policy.obs_encoder.presence = policy.condition_presence[policy.condition_names.index(name)].expand(4,-1)
        expected = DiffusionUnetImagePolicy.compute_loss(policy, batch).item()
        policy.obs_encoder.presence = None
        np.testing.assert_allclose(values[:, 0, c].mean(), expected, rtol=5e-5, atol=1e-7)


def test_preflight_reference_route_on_cpu():
    from scripts.manifeel.generate_usb_utility_labels import check_policy
    policy,batch = model_and_batch()
    result = check_policy(policy,batch)
    assert result['feature_masks_exact'] and result['draws_checked'] == 64


def test_draws_are_restart_and_partition_invariant():
    before = torch.get_rng_state()
    steps,noise = shared_draws([9, 2])
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
    single_steps,single_noise = shared_draws([2])
    np.testing.assert_array_equal(steps[1],single_steps[0])
    np.testing.assert_array_equal(noise[1],single_noise[0])
    assert not np.array_equal(noise[0],noise[1])


def test_stratum_weighting_preserves_signed_values_and_paired_variance():
    steps,_ = shared_draws([0,1])
    baseline = np.arange(128).reshape(2,64)/10 + 2
    delta = np.where(steps < 12, 2., 0.)
    losses = np.stack([baseline, baseline+delta, baseline-1],axis=-1)
    result = aggregate(losses,steps)
    np.testing.assert_allclose(result['utility'], [[.24,-1],[.24,-1]], atol=1e-14)
    np.testing.assert_allclose(result['utility_variance'], 0, atol=1e-29)
    np.testing.assert_allclose(result['k32_utility'].mean(1), result['utility'],atol=1e-14)
    assert not np.isclose(delta.mean(), .24)


def test_complete_window_index_excludes_padding_and_preserves_split():
    def dataset(indices):
        return SimpleNamespace(manifest={'episode_ends':[20,40]},
                               sampler=SimpleNamespace(indices=np.array(indices)))
    training=dataset([[0,15,1,16],[0,16,0,16],[4,20,0,16],[5,20,0,15]])
    validation=dataset([[20,36,0,16],[24,40,0,16]])
    index=complete_index((training,validation))
    np.testing.assert_array_equal(index['split'],[0,0,1,1])
    np.testing.assert_array_equal(index['dataset_index'],[1,2,0,1])
    np.testing.assert_array_equal(index['source_index'],[1,5,21,25])


def test_report_checks_shared_shards_and_emits_pairwise_statistics(tmp_path, monkeypatch):
    import json
    from adavip.manifeel.usb_utility_labels import INDEX_DTYPE
    from adavip.manifeel.utility_label_store import atomic_json, file_hash
    from scripts.manifeel.generate_usb_utility_labels import fingerprint, read_shard
    from scripts.manifeel.report_usb_utility_labels import main
    cfg = {'test': True}
    contract = fingerprint(cfg)
    (tmp_path/'contract.json').write_text(json.dumps(cfg))
    index = np.array([(0,0,0,0,1,1),(1,0,1,1,1,21),(2,1,0,2,1,41)], dtype=INDEX_DTYPE)
    times,noise = shared_draws(index['window_id'])
    for rate in ('00','05','10','20'):
        root=tmp_path/f'drop{rate}'
        (root/'shards').mkdir(parents=True)
        baseline = noise.square().mean((2,3)) if hasattr(noise,'square') else (noise**2).mean((2,3))
        delta = np.arange(1,4)[:,None] * .1 + int(rate)*.001
        losses=np.stack((baseline,baseline+delta,baseline-delta/2),axis=-1)
        reduced=aggregate(losses,times)
        path=root/'shards/000000_000003.npz'
        np.savez_compressed(path,index=index,timesteps=times,noise=noise,losses=losses,**reduced)
        atomic_json(path.with_suffix('.json'),{'contract':contract,'sha256':file_hash(path)})
        read_shard(path,contract,index)
        np.save(root/'window_index.npy',index)
        for key,value in reduced.items():
            np.save(root/f'{key}.npy',value)
        atomic_json(root/'COMPLETE.json',{'contract':contract,'windows':3,
                    'files':{p.name:file_hash(p) for p in root.glob('*.npy')}})
    monkeypatch.setattr('sys.argv',['report','--experiment',str(tmp_path)])
    main()
    report=json.loads((tmp_path/'comparison/report.json').read_text())
    assert len(report['pairwise'])==24 and len(report['distributions'])==16
    assert (tmp_path/'comparison/COMPLETE.json').exists()
    pair=next(r for r in report['pairwise'] if r['split']=='train' and r['modality']=='vision'
              and r['left_dropout']==0 and r['right_dropout']==20)
    assert abs(pair['mean_delta_right_minus_left']-.02)<1e-12
    assert pair['paired_mc_standard_error_rms']<1e-14

@pytest.mark.parametrize('tactile', ['left_tactile_camera_taxim', 'right_tactile_camera_taxim'])
def test_front_view_seven_dimensional_native_reference(tactile):
    from scripts.manifeel.generate_usb_utility_labels import check_policy
    policy, batch = model_and_batch('front', 7, tactile)
    result = check_policy(policy, batch)
    assert result['feature_masks_exact'] and result['draws_checked'] == 64
