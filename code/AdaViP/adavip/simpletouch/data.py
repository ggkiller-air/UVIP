"""Official RGB, task cameras, quantile stats and exact prompt-token spans."""

import dataclasses
from pathlib import Path

import numpy as np
import torch

from .native_imports import initialize
initialize()

from rlinf.data.datasets.openpi_pytorch.univtac import (
    UniVTACTransform, collate_univtac_sft_items,
)
from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_dataset import UniVTACHDF5Dataset

TASKS = ("insert_hole", "insert_tube", "lift_bottle", "lift_can", "pull_out_key", "put_bottle_in_shelf")
PROFILE = "univtac_task_rgb_train_ep0_49_r256_cc224_v1"


def prompt_spans(tokenizer, prompt, normalized_state, tokens):
    """Locate P/L in the *unchanged* native SentencePiece sequence by offsets."""
    clean = prompt.strip().replace("_", " ").replace("\n", " ")
    bins = np.linspace(-1, 1, 257)[:-1]
    state = " ".join(map(str, np.digitize(normalized_state, bins=bins)-1))
    lead = f"Task: {clean}, State: "
    text = f"{lead}{state};\nAction: "
    try:
        encoded = tokenizer._tokenizer.encode(text, add_bos=False, out_type="proto")
    except ValueError:
        encoded = tokenizer._tokenizer.encode(text, add_bos=False, out_type="immutable_proto")
    pieces = list(encoded.pieces)[:len(tokens)-1]
    if [tokenizer._tokenizer.bos_id(), *[p.id for p in pieces]] != tokens[:len(pieces)+1].tolist():
        raise ValueError("Token-span computation changed the official prompt")
    masks = []
    # Numeric state and instruction content only; retain shared syntax/BOS.
    for start, end in ((len(lead), len(lead)+len(state)), (len("Task: "), len("Task: ")+len(clean))):
        mask = np.zeros(len(tokens), dtype=bool)
        for index, piece in enumerate(pieces, start=1):
            mask[index] = piece.end > start and piece.begin < end
        if not mask.any():
            raise ValueError("Truncated or empty P/L token span")
        masks.append(mask)
    if np.any(masks[0] & masks[1]):
        raise ValueError("P/L token spans overlap")
    return masks


def move_observation(obs, device):
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value
    return type(obs)(**{f.name: move(getattr(obs, f.name)) for f in dataclasses.fields(obs)})


class NativeData:
    """Every native anchor including episode tails; optional pooled future cache."""

    def __init__(self, config, future=False, online_future=False):
        kwargs = dict(data_dir=config["data_root"], task=config["task"], action_horizon=50,
                      episode_start=0, episode_end=49, use_tactile=True,
                      tactile_preprocess_profile=PROFILE,
                      norm_stats_path=str(Path(config["teacher"])/"norm_stats.json"))
        if future:
            kwargs.update(use_tactile_future=True, tactile_future_horizon=50,
                          tactile_future_prediction_mode="multi_horizon_pooled", tactile_future_stride=5,
                          tactile_expert_future_cache_path=None if online_future else config["future_cache"],
                          tactile_encoder_path=config["t3_path"])
        self.raw = UniVTACHDF5Dataset(**kwargs)
        self.transform = UniVTACTransform(
            norm_stats_path=kwargs["norm_stats_path"], normalization="quantile",
            tokenizer_path=config["tokenizer"], max_token_len=200, task=config["task"],
            action_horizon=50, use_tactile=True, use_tactile_future=future,
            camera_type=self.raw.camera_type, expected_episodes=self.raw.episode_lengths)

    def __len__(self):
        return len(self.raw)

    def batch(self, ids, device="cuda"):
        items, states, languages = [], [], []
        for index in ids:
            raw = self.raw[int(index)]
            item = self.transform(raw)
            state, language = prompt_spans(self.transform._tokenizer, raw["prompt"],
                                          item["state"][:8], item["tokenized_prompt"])
            items.append(item)
            states.append(state)
            languages.append(language)
        obs, actions, valid = collate_univtac_sft_items(items)
        if valid is not None:
            raise ValueError("Released SimpleTouch uses repeat-tail action supervision")
        return (move_observation(obs, device), actions.to(device),
                torch.as_tensor(np.stack(states), device=device),
                torch.as_tensor(np.stack(languages), device=device))


def presence_table():
    table = np.ones((9, 6), dtype=bool)
    for i in range(6):
        table[i+1, i] = False
    table[7, :2] = False
    table[8, 2:4] = False
    return table


class EpochCursor:
    """Deterministic shuffle with complete, non-dropping epochs and exact resume."""

    def __init__(self, size, batch_size, seed, epoch=0, offset=0):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch, self.offset = epoch, offset

    def take(self, count=None):
        if self.offset == self.size:
            self.epoch += 1
            self.offset = 0
        order = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch])).permutation(self.size)
        count = self.batch_size if count is None else count
        ids = order[self.offset:min(self.offset+count, self.size)]
        self.offset += len(ids)
        return ids

    def take_full(self):
        parts, count = [], 0
        while count < self.batch_size:
            part = self.take(self.batch_size-count)
            parts.append(part)
            count += len(part)
        return np.concatenate(parts)

    def state_dict(self):
        return dict(size=self.size, batch_size=self.batch_size, seed=self.seed,
                    epoch=self.epoch, offset=self.offset)
