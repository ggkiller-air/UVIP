"""Same-state noise control, upstream invariance, and action-unit checks."""

import numpy as np
import pytest
import torch

from adavip.manifeel.l1_counterfactual import CounterfactualProbe, MODES, per_example_metrics, region_donor_indices
from test_stage2_l1 import policy
from test_stage2_policy import make_batch


def prepared(tmp_path):
    model = policy().eval()
    with torch.no_grad():
        for film in model.film_hypernets:
            film.network[-1].weight.normal_(0, .01)
        model.query_projection[-1].weight.normal_(0, .01)
    calibration = tmp_path / "calibration.npz"
    np.savez(calibration, utility_mean=np.ones(9, np.float32), film_mean=np.full((5, 512), .01, np.float32))
    return model, calibration


def test_native_action_identity_and_cleanup(tmp_path):
    model, calibration = prepared(tmp_path)
    observations = make_batch()["obs"]
    with torch.no_grad():
        expected = model.predict_action(observations, generator=torch.Generator().manual_seed(13))
    original_encode = model.encode_stage2
    with CounterfactualProbe(model, calibration) as probe:
        full = probe.run(observations, "full", noise_seed=13)
        repeated = probe.run(observations, "full_repeat", noise_seed=13)
        probe.audit(full, repeated, "full_repeat")
        torch.testing.assert_close(full["action"], expected["action"], rtol=0, atol=0)
        torch.testing.assert_close(full["action_pred"], expected["action_pred"], rtol=0, atol=0)
    assert model.encode_stage2 == original_encode


@pytest.mark.parametrize("mode", [m for m in MODES if m != "full"])
def test_exact_requested_routes_and_same_state_actions(tmp_path, mode):
    model, calibration = prepared(tmp_path)
    observations = make_batch()["obs"]
    with CounterfactualProbe(model, calibration) as probe:
        full = probe.run(observations, "full", noise_seed=29)
        donor = full["utility_raw"].flip(0)
        changed = probe.run(observations, mode, noise_seed=29, donor=donor)
        probe.audit(full, changed, mode, donor)
        assert not torch.equal(full["conditioning"], changed["conditioning"])
        assert not torch.equal(full["action"], changed["action"])
        if mode == "utility_query_mean":
            torch.testing.assert_close(full["film_applied"], changed["film_applied"], rtol=0, atol=0)
        if mode in ("utility_film_mean", "film_mean", "film_off"):
            torch.testing.assert_close(full["query"], changed["query"], rtol=0, atol=0)


def test_saved_generator_state_and_action_dimension_mask(tmp_path):
    model, calibration = prepared(tmp_path)
    observations = make_batch()["obs"]
    generator = torch.Generator().manual_seed(42)
    saved_state = generator.get_state()
    with torch.no_grad():
        original = model.predict_action(observations, generator=generator)
    with CounterfactualProbe(model, calibration) as probe:
        replay = probe.run(observations, "full", generator_state=saved_state)
        torch.testing.assert_close(original["action"], replay["action"], rtol=0, atol=0)
        changed = {k: v.clone() for k, v in replay.items()}
        changed["action"][..., 6] += 10
        changed["action_normalized"][..., 6] += 10
        six = per_example_metrics(replay, changed, 6)
        seven = per_example_metrics(replay, changed, 7)
        assert torch.count_nonzero(six["action_normalized_delta_rms"]) == 0
        assert "gripper_target_delta_m_rms" not in six
        torch.testing.assert_close(seven["gripper_target_delta_m_rms"], torch.full((2,), 10.))
        changed["action"][..., :6] += 1
        metrics = per_example_metrics(replay, changed, 6)
        torch.testing.assert_close(metrics["translation_command_delta_m_rms"], torch.full((2,), .01))
        torch.testing.assert_close(metrics["rotation_command_delta_rad_rms"], torch.full((2,), .05))


def test_region_donors_exclude_postsuccess_and_keep_singletons():
    near = np.array([False, False, True, True, False])
    succeeded = np.array([False, False, False, True, True])
    donor, eligible = region_donor_indices(near, succeeded)
    np.testing.assert_array_equal(donor, [1, 0, 2, 3, 4])
    np.testing.assert_array_equal(eligible, [True, True, False, False, False])
    np.testing.assert_array_equal(near[donor], near)
