"""Generate one paired full/vision/tactile K64 archive from the Ball Sorting L1 E300 EMA."""
import argparse
import json
from pathlib import Path

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from diffusion_policy.common.pytorch_util import dict_apply

from adavip.manifeel.full_sensor_schema import CONDITION_NAMES
from adavip.manifeel.full_sensor_workspace import normalizer_fingerprint
from adavip.manifeel.usb_utility_labels import complete_index, shared_draws, score
from adavip.manifeel.usb_dropout import USBUpstreamDataset
from scripts.manifeel.generate_usb_utility_labels import fingerprint, generate
from scripts.manifeel.train_single_task_teacher import make_config


def load_teacher(root):
    spec = json.loads((root / 'teacher.json').read_text())
    path = Path(spec['checkpoint'])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (spec['bytes'], spec['mtime_ns']):
        raise ValueError('Teacher snapshot changed')
    payload = torch.load(path, map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    cursor = tuple(dill.loads(payload['pickles'][k]) for k in ('epoch', 'global_step'))
    if (cursor != (300, 178200) or cfg.task.name != 'ball_sorting' or cfg.variant != 'sensor_only'
            or cfg.policy.full_input_probability != 0.95):
        raise ValueError('Expected the single-task drop05 E300 EMA')
    teacher = hydra.utils.instantiate(cfg.policy)
    teacher.load_state_dict(payload['state_dicts']['ema_model'], strict=True)
    if normalizer_fingerprint(teacher.normalizer) != spec['normalizer_sha256']:
        raise ValueError('Wrong teacher normalizer')
    return teacher.requires_grad_(False).eval(), cfg


@torch.inference_mode()
def conditions(policy, observations):
    enc = policy.obs_encoder
    tokens = enc.encode_sensor_tokens(policy.normalizer.normalize(observations))
    return torch.stack([enc.fuse_tokens(tokens, policy.condition_presence[CONDITION_NAMES.index(name)]
                                        .expand(len(tokens), -1))
                        for name in ('full', 'vision', 'tactile')])


def main(root):
    teacher, cfg = load_teacher(root)
    teacher.to('cuda')
    base = make_config('ball_sorting', 'five', False, root)
    options = OmegaConf.to_container(base.task.dataset, resolve=True)
    del options['_target_']
    options['shape_meta'] = OmegaConf.to_container(cfg.shape_meta, resolve=True)
    train = USBUpstreamDataset(**options)
    datasets = (train, train.get_validation_dataset())
    index = complete_index(datasets)
    assert np.bincount(index['split']).tolist() == [4356, 120]
    one = torch.utils.data.default_collate([train[int(index[0]['dataset_index'])]])
    batch = dict_apply(one, lambda x: x.to('cuda'))
    with torch.inference_mode():
        packed = conditions(teacher, batch['obs'])
        obs = teacher.normalizer.normalize(batch['obs'])
        for i, name in enumerate(('full', 'vision', 'tactile')):
            flags = teacher.condition_presence[CONDITION_NAMES.index(name)][None]
            torch.testing.assert_close(packed[i], teacher.obs_encoder(obs, flags))
        steps, noise = shared_draws(index['window_id'][:1], action_dim=7)
        result = score(teacher, batch, packed, steps[:, :1], noise[:, :1], chunk=1)
        batch['action_loss_mask'] = torch.ones_like(batch['action'], dtype=torch.bool)
        sample = teacher.prepare_denoising_sample(batch, noise=torch.from_numpy(noise[:, 0]).cuda(),
                                                  timesteps=torch.from_numpy(steps[:, 0]).cuda())
        for i, cond in enumerate(packed):
            np.testing.assert_allclose(result[:, 0, i], teacher.denoising_loss_per_sample(sample, cond).cpu(),
                                       rtol=1e-5, atol=1e-7)
    spec = json.loads((root / 'teacher.json').read_text())
    contract = fingerprint({'teacher': spec, 'dataset': train.manifest, 'draw_seed': 20261115,
                            'masks': ['full', 'vision', 'tactile']})
    generate(teacher, datasets, index, root / 'labels', contract, [], epoch=300, updates=178200,
             encode=conditions, mask_description='Remove three vision tokens or two tactile tokens and their flags; retain state',
             normalization='L1 E300 EMA normalizer; raw signed utility')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    main(args.root)
