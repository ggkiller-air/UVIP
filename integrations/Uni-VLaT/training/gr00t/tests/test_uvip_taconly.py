import copy
import json

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.configs.finetune_config import resolve_tactile_mode, configure_tactile_data_windows


def test_taconly_overrides_dream_flags_and_never_loads_future_targets():
    settings=resolve_tactile_mode('taconly',use_tactile='dream',dream_state=True,
        dream_vision=True,use_tactile_temporal=True,use_delta_targets=True)
    assert settings.use_tactile=='input'
    assert not any((settings.dream_state,settings.dream_vision,settings.use_tactile_temporal,
                    settings.use_delta_targets))
    config=copy.deepcopy(MODALITY_CONFIGS['unitree_g1_sonic'])
    configure_tactile_data_windows(config,settings,dream_horizon=4,vision_horizon=4,tactile_history_length=4)
    for name in ('tactile','state','video'):
        assert config[name].delta_indices==[0]
    assert len(config['action'].delta_indices)==40


def test_restored_teacher_keeps_modern_resize_without_conflicting_legacy_defaults(tmp_path):
    from gr00t.configs.base_config import Config
    from gr00t.uvip.launch import restored_teacher_config
    from gr00t.experiment.experiment import warn_configs
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'Gr00tN1d7',
        'shortest_image_edge':256,'crop_fraction':.95,'use_albumentations_transforms':True}))
    config=Config();config.model=restored_teacher_config(tmp_path,tmp_path/'backbone')
    warn_configs(config)
    assert config.model.shortest_image_edge==256 and config.model.crop_fraction==.95
    assert config.model.image_crop_size is None and config.model.image_target_size is None
