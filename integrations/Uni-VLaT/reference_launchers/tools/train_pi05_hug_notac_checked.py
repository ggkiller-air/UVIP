"""π0.5 NoTac 30K for audited tasks, using saved reference stats."""
import argparse
import dataclasses
import json
import shutil
from pathlib import Path
import train_pi05_task_absolute_checked as common
from openpi.training import config as config_lib

ROOT, REPO = common.ROOT, common.REPO
TASK_INFO = {
 'composed': ('composed_prompt_corrected_v2', ROOT / 'runtime/pi05_tasks_absolute_30k/composed_pi05_ours_all_absolute_8gpu_30k_20260915'),
 'hug': ('hug_human', ROOT / 'runtime/pi05_tasks_absolute_30k/hug_pi05_ours_all_absolute_normsafe_8gpu_30k_20260916'),
 'basket_loading': ('dynamic_load_merged_clean_v2', ROOT / 'runtime/pi05_tasks_absolute_30k/basket_loading_pi05_ours_all_absolute_8gpu_30k_20260915'),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=list(TASK_INFO), required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    assets = ROOT / 'runtime/pi05_tasks_absolute_30k' / args.run
    assets.mkdir(parents=True, exist_ok=True)
    repo_id, reference_dir = TASK_INFO[args.task]
    reference = json.loads((reference_dir / 'effective_config.json').read_text())
    audit = json.loads((reference_dir / 'dataset_audit.json').read_text())
    dataset = ROOT / 'data' / repo_id
    assert audit['manifest'] == common.snapshot(dataset)
    tasks = [json.loads(x) for x in (dataset / 'meta/tasks.jsonl').read_text().splitlines() if x.strip()]
    assert tasks == reference['dataset_tasks']
    if args.prepare_only:
        (assets / repo_id).mkdir(exist_ok=True)
        shutil.copy2(reference_dir / f'{repo_id}/norm_stats.json', assets / f'{repo_id}/norm_stats.json')
        shutil.copy2(reference_dir / 'dataset_audit.json', assets / 'dataset_audit.json')
    assert common.digest(assets / f'{repo_id}/norm_stats.json') == reference['norm_stats_sha256']
    base = config_lib.get_config('pi05_sonic_notactile')
    cfg = dataclasses.replace(base, exp_name=args.run, project_name='univlat',
        model=dataclasses.replace(base.model, use_tactile=False, use_tactile_dream=False,
            use_tactile_temporal=False, dream_state=False, dream_vision=False, use_delta_targets=False),
        data=dataclasses.replace(base.data, repo_id=repo_id, assets=config_lib.AssetsConfig(assets_dir=str(assets), asset_id=repo_id)),
        weight_loader=dataclasses.replace(base.weight_loader, params_path=reference['weight_loader']['params_path']),
        checkpoint_base_dir=str(ROOT / 'outputs' / args.task / 'openpi'),
        batch_size=64, fsdp_devices=8, num_workers=4, num_train_steps=30000,
        save_interval=5000, keep_period=5000, eval_interval=1000, val_batches=8,
        log_interval=10, lambda_tactile=0., lambda_state=0., lambda_vision=0., resume=True)
    for field in ('seed', 'batch_size', 'fsdp_devices', 'num_train_steps', 'val_ratio', 'save_interval', 'eval_interval'):
        assert getattr(cfg, field) == reference[field], field
    assert dataclasses.asdict(cfg.lr_schedule) == reference['lr_schedule']
    assert dataclasses.asdict(cfg.optimizer) == reference['optimizer']
    assert all(not getattr(cfg.model,k) for k in ('use_tactile','use_tactile_dream','use_tactile_temporal','dream_state','dream_vision'))
    assert (cfg.lambda_tactile,cfg.lambda_state,cfg.lambda_vision)==(0.,0.,0.)
    assert (Path(cfg.weight_loader.params_path) / '_METADATA').is_file()
    dc = cfg.data.create(cfg.assets_dirs,cfg.model)
    assert not dc.tactile_keys and not dc.state_sequence_keys and not dc.vision_sequence_keys
    assert dc.prompt_from_task and dc.drop_incomplete_sequences
    effective = dataclasses.asdict(cfg)
    effective.update(source_sha256=common.code_snapshot(), launcher_sha256=common.digest(Path(__file__)),
        common_launcher_sha256=common.digest(Path(common.__file__)), dataset_tasks=tasks,
        norm_stats_sha256=common.digest(assets/f'{repo_id}/norm_stats.json'), checkpoint_dir=str(cfg.checkpoint_dir),
        reference_ours=str(reference_dir), verified_mode='NoTac: images + language + current state; action loss only')
    encoded=json.dumps(effective,default=str,indent=2)
    contract=assets/'effective_config.json'
    if args.prepare_only:
        contract.write_text(encoded)
        from openpi.training import data_loader
        import torch
        for split in ('train','val'):
            loader=data_loader.create_data_loader(dataclasses.replace(cfg,batch_size=2,num_workers=0),framework='pytorch',shuffle=False,num_batches=1,split=split)
            obs,action=next(iter(loader))
            assert action.shape==(2,40,78) and obs.state.shape==(2,78)
            assert obs.tactile is None and obs.future_images is None
            assert torch.isfinite(action).all() and action.abs().max()<100
            print('[NOTAC_BATCH_PASS]',split,action.shape,obs.state.shape,'tactile=None future_images=None',flush=True)
        (assets/'READY').write_text(common.digest(contract))
        print('[PREPARE_PASS]',flush=True)
        return
    assert (assets/'READY').read_text()==common.digest(contract)
    assert json.loads(encoded)==json.loads(contract.read_text()), 'Configuration/code drift'
    print('[CONTRACT]',encoded,flush=True)
    import jax
    assert jax.device_count()==8 and jax.process_count()==1
    from scripts import train
    train.main(cfg)
    final=Path(cfg.checkpoint_dir)/'29999'
    assert (final/'_CHECKPOINT_METADATA').is_file() and (final/'params/_METADATA').is_file()
    (assets/'DONE').write_text(str(final))
    print(f'[TRAIN_COMPLETED] {args.task}_notac 30000 updates',final,flush=True)


if __name__=='__main__':
    main()
