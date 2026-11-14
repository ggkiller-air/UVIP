"""Check a pretrained-Teacher smoke without training another Teacher."""
import argparse
import json
from pathlib import Path

import torch

from gr00t.configs.base_config import Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from .config import atomic_json, read_recipe, runtime_fingerprint
from .labels import LabelBank
from .launch import MatchedPipeline
from .pretrained import teacher_path
from .verify import verify_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--backbone', required=True)
    args = parser.parse_args()
    recipe = read_recipe(args.config)
    bank = LabelBank(args.root / 'labels', allow_smoke=True)
    student = verify_training(args.root / 'student', 3, 1, True, require_eval=False)
    checkpoint = Path(student['checkpoint'])
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    utility = [row['utility_loss'] for row in state['log_history'] if 'utility_loss' in row]
    # Resume must include the scheduler and all per-rank RNG states.
    scheduler = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=True)
    if scheduler['last_epoch'] != 3:
        raise ValueError('Student scheduler was not restored/advanced to step 3')
    if 'checkpoint-2' not in (args.root / 'student_resume.log').read_text():
        raise ValueError('Missing evidence of resuming checkpoint-2')
    config = Config().load(args.root / 'resolved_baseline.yaml')
    if len(list(checkpoint.glob('rng_state*.pth'))) != config.training.num_gpus:
        raise ValueError('Missing per-rank RNG states')
    model, info = Gr00tN1d7.from_pretrained(
        checkpoint, model_name=args.backbone, local_files_only=True,
        transformers_loading_kwargs={'local_files_only': True}, output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys')):
        raise ValueError('UVIP checkpoint restore is not strict')
    # Reload the Student's saved processor, with no Teacher involved in inference.
    config.model = model.config
    config.uvip_external_teacher = str(checkpoint)
    config.training.start_from_checkpoint = str(checkpoint)
    folder = args.root / 'portable_check'
    folder.mkdir(exist_ok=True)
    pipeline = MatchedPipeline(config, folder)
    train, _ = pipeline._create_dataset(folder)
    dataset = train.datasets[0]
    episode, frame = next(iter(bank.values))
    batch = pipeline._create_collator()([dataset.get_datapoint(dataset.episode_loader[episode], frame)])['inputs']
    for key in ('action', 'action_mask', 'future_pixel_values', 'future_image_grid_thw', 'uvip_target'):
        batch.pop(key, None)
    batch['state'] = batch['state'][:, :model.config.state_history_length]
    if 'tactile' in batch:
        batch['tactile'] = batch['tactile'][:, :model.action_head.tactile_history_length]
    model.cuda().eval().requires_grad_(False)
    with torch.no_grad():
        output = model.get_action(batch)
    if output['action_pred'].shape != (1, 40, 132) or not torch.isfinite(output['action_pred']).all():
        raise ValueError('Invalid portable action output')
    if not torch.isfinite(output['uvip_utility']).all():
        raise ValueError('Invalid portable utility output')
    atomic_json(args.root / 'SMOKE_PASS.json', {
        'complete': True, 'world_size': config.training.num_gpus,
        'source_fingerprint': runtime_fingerprint(), 'recipe': recipe,
        'teacher_checkpoint': str(teacher_path(recipe)), 'student': student,
        'label_windows': len(bank.values), 'utility_shape': list(output['uvip_utility'].shape),
        'portable_inference': True, 'resume_checkpoint': 2, 'scheduler_step': 3,
        'utility_logged_values': utility,
    })
    print('PRETRAINED_UVIP_SMOKE_PASS', args.root, flush=True)


if __name__ == '__main__':
    main()
