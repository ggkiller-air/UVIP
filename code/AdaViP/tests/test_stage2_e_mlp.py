"""E_MLP changes only fusion, retaining E's information, weights and protocol."""

import copy

import pytest
import torch

from adavip.manifeel.full_sensor_evaluation import stage2_variant
from adavip.manifeel.stage2_ablation_workspace import parameter_report, validate_gradient_routes
from adavip.manifeel.stage2_main_ablation import audit_pruned_initialization
from scripts.manifeel.train_stage2_t2 import set_stage_trainability
from test_stage2_l1 import policy
from test_stage2_policy import make_batch


def test_e_mlp_common_weights_rng_and_matched_fusion_budget():
    full = policy()
    baseline, mlp = copy.deepcopy(full), copy.deepcopy(full)
    baseline.apply_ablation("E")
    rng = torch.get_rng_state().clone()
    mlp.apply_ablation("E_MLP")
    assert torch.equal(rng, torch.get_rng_state())
    audit = audit_pruned_initialization(full.state_dict(), mlp)
    assert audit["surviving_tensors_exact"]
    for name, tensor in mlp.state_dict().items():
        if not name.startswith("final_fusion."):
            torch.testing.assert_close(tensor, baseline.state_dict()[name], rtol=0, atol=0)
    for name in ("utility_predictor", "z_projection", "utility_projection",
                 "film_hypernets", "query_projection", "cross_attention", "fusion_ff"):
        assert getattr(mlp, name) is None
    old = sum(p.numel() for module in (baseline.cross_attention, baseline.fusion_ff,
                                      baseline.fusion_norm) for p in module.parameters())
    new = sum(p.numel() for module in (mlp.final_fusion, mlp.fusion_norm) for p in module.parameters())
    assert (old, new) == (526592, 526308)
    assert abs(new - old) / old < .0006
    report = parameter_report(mlp)
    assert report["final_fusion"]["total"] == audit["new_fusion_elements"] == 525796
    assert stage2_variant(mlp.state_dict(), {"variant": "stage2_mlp_fusion"}) == "stage2_mlp_fusion"
    with pytest.raises(ValueError, match="disagrees"):
        stage2_variant(mlp.state_dict(), {"variant": "stage2_transformer"})


def test_e_mlp_preserves_context_and_all_tokens_and_ignores_labels():
    model = policy()
    model.apply_ablation("E_MLP")
    batch = make_batch()
    seen = []
    handle = model.final_fusion.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    encoded = model.encode_stage2(batch["obs"])
    handle.remove()
    assert encoded["modulated"] is encoded["tokens"]
    assert encoded["query"] is encoded["z_t"]
    assert tuple(encoded["tokens"].shape[1:]) == (7, 256)
    torch.testing.assert_close(seen[0], torch.cat((encoded["z_t"], encoded["tokens"].flatten(1)), -1),
                               rtol=0, atol=0)
    seen[0].retain_grad()
    encoded["conditioning"].square().mean().backward()
    assert all(bool(chunk.count_nonzero()) for chunk in seen[0].grad.split(256, dim=-1))
    sample = model.prepare_denoising_sample(batch)
    expected = model.training_losses(batch, "B", sample)
    del batch["utility"]
    actual = model.training_losses(batch, "B", sample)
    torch.testing.assert_close(actual["action_loss"], expected["action_loss"], rtol=0, atol=0)
    assert actual["utility_loss"] == 0 and actual["u_hat"].numel() == 0


def test_e_mlp_gradient_routes_and_stage_freezing():
    model = policy()
    model.apply_ablation("E_MLP")
    for stage in ("A", "B", "C"):
        set_stage_trainability(model, stage)
        assert all(p.requires_grad == (stage != "A") for p in model.final_fusion.parameters())
    report = validate_gradient_routes(model, make_batch())
    for stage in ("B", "C"):
        assert report[stage]["final_fusion"]["nonzero_gradient_elements"] > 0


def test_teacher_identity_accepts_language_metadata_and_rejects_wrong_epoch(tmp_path, monkeypatch):
    import numpy as np
    from omegaconf import OmegaConf
    from scripts.manifeel import train_stage2_l1_s0 as entry

    teacher = policy()
    (tmp_path / "metadata").mkdir()
    np.savez(tmp_path / "metadata/teacher_normalizer.npz",
             **{k: v.numpy() for k, v in teacher.normalizer.state_dict().items()})
    metadata = dict(epoch=50, global_step=55700, batch_in_epoch=0, weights="ema",
                    variant="language_conditioning_l1", language_variant="l1")
    cfg = OmegaConf.create({"policy": {"full_input_probability": 1.0}})
    monkeypatch.setattr(entry, "file_sha256", lambda path: entry.TEACHER_SHA256)
    monkeypatch.setattr(entry, "load_evaluation_policy", lambda *a, **kw: (teacher, cfg, metadata))
    assert entry.load_teacher(tmp_path / "teacher.ckpt", tmp_path)[0] is teacher
    metadata["epoch"] = 49
    with pytest.raises(ValueError, match="Wrong Teacher"):
        entry.load_teacher(tmp_path / "teacher.ckpt", tmp_path)
