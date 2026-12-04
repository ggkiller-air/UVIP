"""Paired per-window utility for the native USB paper-input DP teachers."""

from __future__ import annotations

import numpy as np
import torch

from adavip.manifeel.utility_k64_precision import BASE_COUNTS, STRATA, STRATUM_WEIGHTS

CONDITIONS = ("full", "remove_vision", "remove_tactile")
DIMENSIONS = CONDITIONS[1:]
INDEX_DTYPE = np.dtype([(key, "<i8") for key in
    ("window_id", "split", "dataset_index", "episode_index", "anchor", "source_index")])


def complete_index(datasets):
    """Select actual sampler rows with complete history and action, preserving splits."""
    rows = []
    for split, dataset in enumerate(datasets):
        ends = np.asarray(dataset.manifest["episode_ends"])
        for index, (start, end, sample_start, sample_end) in enumerate(dataset.sampler.indices):
            if sample_start != 0 or sample_end != 16 or end - start != 16:
                continue
            episode = int(np.searchsorted(ends, start, side="right"))
            origin = 0 if episode == 0 else int(ends[episode - 1])
            assert start >= origin and end <= ends[episode]
            rows.append((len(rows), split, index, episode, start + 1 - origin, start + 1))
    result = np.asarray(rows, dtype=INDEX_DTYPE)
    assert len(set(zip(result["episode_index"], result["anchor"]))) == len(result)
    return result


def shared_draws(window_ids, seed=20261115, *, action_dim=6):
    """Independent window streams shared across all teachers and intervention conditions."""
    steps, noises = [], []
    for identity in window_ids:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(identity), 0]))
        steps.append(np.concatenate([np.concatenate([
            rng.integers(low, high, size=count, dtype=np.int64)
            for (low, high), count in zip(STRATA, BASE_COUNTS)]) for _ in range(4)]))
        noise_seed = int(np.random.SeedSequence([seed, int(identity), 1]).generate_state(1)[0])
        noises.append(torch.randn(64, 16, action_dim, generator=torch.Generator().manual_seed(noise_seed)).numpy())
    return np.stack(steps), np.stack(noises)


def aggregate(losses, timesteps):
    """Estimate uniform-timestep utility and paired Monte Carlo variance, without clipping."""
    losses = np.asarray(losses, dtype=np.float64)
    if losses.shape != (len(timesteps), 64, 3) or timesteps.shape != losses.shape[:2]:
        raise ValueError("Expected [windows,64,3] losses")
    if not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Invalid denoising losses")

    def estimate(first, last):
        values, times = losses[:, first:last], timesteps[:, first:last]
        means = np.zeros((len(losses), 3))
        variance = np.zeros((len(losses), 2))
        for (low, high), count, weight in zip(STRATA, BASE_COUNTS, STRATUM_WEIGHTS):
            mask = (times >= low) & (times < high)
            n = count * (last - first) // 16
            if not np.all(mask.sum(1) == n):
                raise ValueError("Invalid stratified timestep counts")
            selected = values[mask].reshape(len(losses), n, 3)
            delta = selected[:, :, 1:] - selected[:, :, :1]
            means += weight * selected.mean(1)
            variance += weight ** 2 * delta.var(1, ddof=1) / n
        return means, variance

    means, variance = estimate(0, 64)
    halves = [estimate(0, 32)[0], estimate(32, 64)[0]]
    return {"weighted_losses": means, "utility": means[:, 1:] - means[:, :1],
            "utility_variance": variance,
            "k32_utility": np.stack([x[:, 1:] - x[:, :1] for x in halves], axis=1)}


def modality_keys(policy):
    """Identify the two paper-input image blocks in semantic order."""
    keys = policy.obs_encoder.rgb_keys
    cameras = [key for key in keys if key in ('front', 'wrist')]
    tactile = [key for key in keys if key in ('left_tactile_camera_taxim', 'right_tactile_camera_taxim')]
    if len(keys) != 2 or len(cameras) != 1 or len(tactile) != 1:
        raise ValueError(f'Unexpected paper-input sensors: {keys}')
    return cameras[0], tactile[0]


@torch.inference_mode()
def conditionings(policy, observations):
    """Apply the trained feature-zero intervention, with explicit modality names."""
    encoder = policy.obs_encoder
    if (encoder.low_dim_keys != ["state"] or policy.n_obs_steps != 2
            or policy.action_dim not in (6, 7) or policy.horizon != 16):
        raise ValueError("Only native USB paper-input teachers are supported")
    normalized = policy.normalizer.normalize(observations)
    flat = {key: value[:, :2].flatten(0, 1) for key, value in normalized.items()}
    batch = len(observations["state"])
    if encoder.presence is not None:
        raise ValueError("Stale encoder presence mask")
    # Each frame follows the native sorted RGB-key order, then the seven state values.
    features = encoder(flat).reshape(batch, 2, 1031)
    result = [features.flatten(1)]
    for name in modality_keys(policy):
        masked = features.clone()
        position = encoder.rgb_keys.index(name) * 512
        masked[:, :, position:position + 512] = 0
        result.append(masked.flatten(1))
    return torch.stack(result)


@torch.inference_mode()
def score(policy, batch, conditions, timesteps, noise, chunk=64):
    """Return individual epsilon MSEs; never invoke the batch-reduced training loss."""
    count, draws = timesteps.shape
    if noise.shape != (count, draws, 16, policy.action_dim) or conditions.ndim != 3 or conditions.shape[:2] != (3, count):
        raise ValueError("Invalid paired scoring shapes")
    if policy.noise_scheduler.config.prediction_type != "epsilon" or chunk < 1:
        raise ValueError("Expected epsilon prediction and positive batching")
    device = conditions.device
    actions = policy.normalizer["action"].normalize(batch["action"])
    noises = torch.as_tensor(noise.reshape(-1, 16, policy.action_dim), device=device)
    times = torch.as_tensor(timesteps.reshape(-1), device=device)
    result = torch.empty((count * draws, 3), device=device)
    for start in range(0, count * draws, chunk):
        stop = min(start + chunk, count * draws)
        ids = torch.arange(start, stop, device=device) // draws
        eps, t = noises[start:stop], times[start:stop]
        noisy = policy.noise_scheduler.add_noise(actions[ids], eps, t)
        for condition in range(3):
            prediction = policy.model(noisy, t, global_cond=conditions[condition, ids])
            result[start:stop, condition] = (prediction - eps).square().mean((1, 2))
    return result.reshape(count, draws, 3).cpu().numpy()
