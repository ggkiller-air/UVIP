"""Check causal intervention routes and noninvasive trace collection."""

import numpy as np
import pytest
import torch

from adavip.manifeel.l1_analysis_probe import L1AnalysisProbe, attention_probabilities, calibration_means
from test_stage2_l1 import policy
from test_stage2_policy import make_batch


def test_attention_reconstruction_matches_native_weights():
    torch.manual_seed(71)
    attention = torch.nn.MultiheadAttention(256, 4, batch_first=True).eval()
    q, kv = torch.randn(2, 1, 256), torch.randn(2, 7, 256)
    _, expected = attention(q, kv, kv, need_weights=True, average_attn_weights=False)
    torch.testing.assert_close(attention_probabilities(attention, (q, kv, kv)), expected)


@pytest.mark.parametrize("mode", ["full", "utility_mean", "utility_film_mean", "utility_query_mean",
                                  "film_off", "film_mean", "film_scale025", "film_scale050"])
def test_hooks_preserve_control_and_modify_only_requested_routes(tmp_path, mode):
    model = policy().eval()
    # Nonzero learned-like FiLM/query, otherwise identity initialization masks bugs.
    with torch.no_grad():
        for net in model.film_hypernets:
            net.network[-1].weight.normal_(0, .01)
        model.query_projection[-1].weight.normal_(0, .01)
    obs = make_batch()["obs"]
    with torch.no_grad():
        expected = model.encode_stage2(obs)["conditioning"]
        expected_action = model.predict_action(obs, generator=torch.Generator().manual_seed(17))["action"]
    path = tmp_path / "means.npz"
    np.savez(path, utility_mean=np.ones(9, np.float32), film_mean=np.ones((5, 512), np.float32) * .01)
    probe = L1AnalysisProbe(model, mode, path)
    with torch.no_grad():
        actual = model.encode_stage2(obs)["conditioning"]
        action = model.predict_action(obs, generator=torch.Generator().manual_seed(17))["action"]
    if mode == "full":
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(action, expected_action, rtol=0, atol=0)
    else:
        assert not torch.equal(actual, expected)
    result = probe.save(tmp_path)
    assert result["audit"]["native_conditioning_bitwise_equal"]
    assert result["checks"]["intervention_verified"]


def test_calibration_excludes_postsuccess_and_weights_episodes_equally():
    utilities = np.zeros((3, 2, 9))
    utilities[:, 0] = np.array([2, 100, 100])[:, None]
    utilities[:, 1] = np.array([4, 6, 8])[:, None]
    films = np.broadcast_to(utilities[:, :, :1, None], (3, 2, 5, 512)).copy()
    result = calibration_means({"utility_raw": utilities, "film_raw": films}, np.array([8, -1]), 8)
    np.testing.assert_array_equal(result["utility_mean"], np.full(9, 4.))
    np.testing.assert_array_equal(result["decision_counts"], [1, 3])
