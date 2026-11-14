"""Fail closed for the named Sweep all-absolute retraining recipe."""
import math
from omegaconf import OmegaConf


def validate_sweep_absolute_contract(cfg, model=None):
    if cfg.get("method_contract", None) != "sweep_absolute_axial_v1":
        return
    a, d = cfg.framework.action_model, cfg.datasets.vla_data
    for section in (a, d):
        for key, expected in dict(tactile_mode="dream", dream_state=True, dream_vision=True,
                                  use_tactile_temporal=True, tactile_history_length=4,
                                  use_delta_targets=False, dream_horizon=4, vision_horizon=4).items():
            assert section.get(key) == expected, (key, section.get(key), expected)
    for key, expected in dict(lambda_tactile=.05, lambda_state=.005, lambda_vision=.005).items():
        assert math.isclose(float(a[key]), expected), (key, a[key])
    p = a.tactile_preprocess
    for key, expected in dict(representation="vest_right_axial_profile", circular_axis="cols",
                              axial_top_k=3, deadband=2., input_gate_init=.1).items():
        assert p[key] == expected, (key, p[key])
    assert list(p.region_mask) == [1, 1, 1, 1, 1, 1, 0, 1]
    assert list(p.region_scales) == [16, 16, 23, 16, 21, 16, 30, 42]
    assert a.tactile_encoder_type == "mlp"
    assert (a.action_horizon, a.action_dim, a.state_dim) == (40, 78, 46)
    assert cfg.trainer.max_train_steps == 120000
    assert cfg.trainer.checkpoint_count == 12
    assert d.data_mix == "desk_sweep"
    assert cfg.wandb_entity == "1591219648-beihang-university"
    assert cfg.wandb_project == "univlat"
    if model is not None:
        head = model.action_model
        assert head.use_delta_targets is False
        assert head.use_tactile_temporal is True and head.tactile_history_length == 4
        assert head.dream_state and head.dream_vision and head.use_tactile_dream
        assert (head.lambda_tactile, head.lambda_state, head.lambda_vision) == (.05, .005, .005)
        assert head.tactile_encoder.per_region.region_sizes == (48, 40, 8, 4, 8, 4, 34)
        assert head.tactile_target_encoder.preprocess == head.tactile_encoder.preprocess
        assert math.isclose(float(head.tactile_input_gate_logit.detach().sigmoid().cpu()), .1, rel_tol=1e-5)
    print("[CONTRACT VERIFIED] Sweep StarVLA OURS: all_absolute; temporal=4; vest+right axial cols; lambda=.05/.005/.005; steps=120000", flush=True)
