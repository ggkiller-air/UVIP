"""Analytical vector examples and repeated-measure aggregation checks."""

import numpy as np

from scripts.manifeel.analyze_l1_path_interactions import response_metrics, extract_deltas, aggregate


def test_aligned_additive_and_opposed_vectors():
    f = np.array([[1., 0.], [1., 0.]])
    q = np.array([[2., 0.], [-1., 0.]])
    results = response_metrics(f, q, f + q)
    np.testing.assert_allclose(results["path_cosine"], [1., -1.])
    np.testing.assert_allclose(results["interaction_residual_rms"], [0., 0.])
    np.testing.assert_allclose(results["linear_sum_attenuation"], [0., 1.], atol=1e-14)


def test_nonadditive_residual_and_near_zero_cosine():
    f = np.array([[1., 0.], [1e-9, 0.]])
    q = np.array([[0., 1.], [0., 1e-9]])
    both = np.array([[2., 2.], [0., 0.]])
    results = response_metrics(f, q, both)
    np.testing.assert_allclose(results["path_cosine"][0], 0.)
    assert np.isnan(results["path_cosine"][1])
    np.testing.assert_allclose(results["interaction_residual_rms"][0], 1.)
    np.testing.assert_allclose(results["interaction_relative_to_path_sum"][0], 1 / np.sqrt(2))
    assert np.isfinite(results["interaction_relative_to_path_sum"]).all()


def test_excludes_unused_gripper_dimension():
    data = {f"{mode}__action_normalized": np.zeros((2, 8, 7)) for mode in
            ("full", "utility_film_mean", "utility_query_mean", "utility_mean")}
    data["utility_mean__action_normalized"][..., 6] = 100
    six = extract_deltas(data, "action_normalized", 6)
    seven = extract_deltas(data, "action_normalized", 7)
    assert not any(np.count_nonzero(x) for x in six)
    assert np.count_nonzero(seven[2]) == 16


def test_noise_then_episode_then_run_equal_weights_and_null_cosine():
    rows = []
    for run, env, decision, values in (("a", 0, 0, [0., 2.]), ("a", 0, 1, [4., 4.]),
                                      ("a", 1, 0, [10., 10.]), ("b", 0, 0, [20., 20.])):
        for noise, value in enumerate(values):
            rows.append(dict(task="task", near=False, source_run=run, environment=env, decision=decision,
                             noise_seed=noise, metrics={"action_path_cosine": None,
                                                       "conditioning_path_cosine": None, "value": value}))
    episodes, runs, groups = aggregate(rows)
    all_group = next(g for g in groups if g["region"] == "all")
    # Run a: episode0=(1+4)/2=2.5, episode1=10 =>6.25; run b=20.
    assert all_group["metrics"]["value"] == 13.125
    assert all_group["metrics"]["action_path_cosine"] is None
    assert all_group["cosine_valid_episodes"]["action"] == 0
