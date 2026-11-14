#!/usr/bin/env python3
"""Offline Hug policy attention and deterministic tactile-ablation analysis.

This script never sends robot commands.  It holds the recorded camera/state/
language observation and the diffusion seed fixed, changes only the tactile
packet, and records both the resulting 40-step action chunk and selected
attention statistics from the policy internals.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DATASET = REPO_ROOT / "outputs" / "hug_merged_clean"
DEFAULT_PROMPT = "Walk up to the person, gently hug them, hold briefly, and release."
TACTILE_KEYS = ("vest", "left_arm", "right_arm")
REGION_LABELS = (
    "front_chest",
    "back",
    "vest_left_upper",
    "vest_left_shoulder",
    "vest_right_upper",
    "vest_right_shoulder",
    "left_sleeve_axial",
    "right_sleeve_axial",
)
BODY_GROUPS = {
    "legs": (0, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "left_hand": (22, 29),
    "right_arm": (29, 36),
    "right_hand": (36, 43),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", type=int, default=50)
    parser.add_argument("--frames", default="112,225,285")
    parser.add_argument("--phases", default="no_contact,light_contact,stable_hug")
    parser.add_argument("--seed", type=int, default=260830)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_video_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_index}: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def source_paths(dataset: Path, episode: int) -> tuple[Path, Path, Path]:
    stem = f"episode_{episode:06d}"
    parquet = dataset / "data" / "chunk-000" / f"{stem}.parquet"
    videos = dataset / "videos" / "chunk-000"
    left = videos / "observation.images.ego_view_left" / f"{stem}.mp4"
    right = videos / "observation.images.ego_view_right" / f"{stem}.mp4"
    for path in (parquet, left, right):
        if not path.is_file():
            raise FileNotFoundError(path)
    return parquet, left, right


def build_observation(table, frame: int, left_video: Path, right_video: Path) -> tuple[dict, dict]:
    q = np.asarray(table["observation.state"][frame].as_py(), dtype=np.float32)
    gravity = np.asarray(
        table["observation.projected_gravity"][frame].as_py(), dtype=np.float32
    )
    tactile = {
        key: np.asarray(
            table[f"observation.tactile_{key}"][frame].as_py(), dtype=np.uint8
        )
        for key in TACTILE_KEYS
    }
    observation = {
        "video": {
            "ego_view_left": read_video_frame(left_video, frame)[None, None],
            "ego_view_right": read_video_frame(right_video, frame)[None, None],
        },
        "state": {},
        "language": {"annotation.human.task_description": [[DEFAULT_PROMPT]]},
        "q": q[None, None],
        "timestamps": float(table["timestamp"][frame].as_py()),
        "tactile": {key: value[None, None] for key, value in tactile.items()},
    }
    # The merged-clean state layout is the canonical 43-DoF Unitree G1 Sonic
    # ordering recorded in meta/info.json.  Spell the slices out here so this
    # offline analysis does not depend on Pinocchio/robot hardware packages.
    observation["state"].update(
        {
            "left_leg": q[None, None, 0:6],
            "right_leg": q[None, None, 6:12],
            "waist": q[None, None, 12:15],
            "left_arm": q[None, None, 15:22],
            "left_hand": q[None, None, 22:29],
            "right_arm": q[None, None, 29:36],
            "right_hand": q[None, None, 36:43],
        }
    )
    observation["state"]["projected_gravity"] = gravity[None, None]
    return observation, tactile


def tactile_variants(tactile: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    raw = {key: value.copy() for key, value in tactile.items()}
    variants = {"recorded": raw}
    for label, removed in (
        ("zero_all", set(TACTILE_KEYS)),
        ("zero_vest", {"vest"}),
        ("zero_left", {"left_arm"}),
        ("zero_right", {"right_arm"}),
    ):
        variants[label] = {
            key: (np.zeros_like(value) if key in removed else value.copy())
            for key, value in raw.items()
        }
    variants["swap_arms"] = {
        "vest": raw["vest"].copy(),
        "left_arm": raw["right_arm"].copy(),
        "right_arm": raw["left_arm"].copy(),
    }
    return variants


def fixed_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def action_effect(raw: np.ndarray, changed: np.ndarray) -> dict:
    delta = changed - raw
    result = {
        "rms_all": rms(delta),
        "max_abs": float(np.max(np.abs(delta))),
        "first_step_rms": rms(delta[0]),
        "per_step_rms": [rms(row) for row in delta],
    }
    if delta.shape[-1] == 43:
        result["body_group_rms"] = {
            name: rms(delta[:, start:end]) for name, (start, end) in BODY_GROUPS.items()
        }
    return result


class AttentionRecorder:
    """Aggregate attention on-device without changing the model forward path."""

    def __init__(self, action_head):
        self.action_head = action_head
        self.enabled = False
        self.handles = []
        self.self_step_slot: list[torch.Tensor] = []
        self.self_step_group: list[torch.Tensor] = []
        self.self_layer: list[int] = []
        self.cross_binned: dict[str, list[torch.Tensor]] = {"vision": [], "text": []}
        self.cross_entropy: dict[str, list[torch.Tensor]] = {"vision": [], "text": []}
        self.cross_top1: dict[str, list[torch.Tensor]] = {"vision": [], "text": []}
        self.cross_layer: dict[str, list[int]] = {"vision": [], "text": []}
        self.region_tokens: torch.Tensor | None = None
        self.n_tactile = int(getattr(action_head, "n_tactile_tokens", 0))
        for index, block in enumerate(action_head.model.transformer_blocks):
            handle = block.attn1.register_forward_pre_hook(
                self._make_hook(index), with_kwargs=True
            )
            self.handles.append(handle)
        if self.n_tactile:
            self.handles.append(
                action_head.tactile_encoder.per_region.register_forward_hook(
                    self._capture_region_tokens
                )
            )

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def reset_records(self) -> None:
        self.self_step_slot.clear()
        self.self_step_group.clear()
        self.self_layer.clear()
        for category in ("vision", "text"):
            self.cross_binned[category].clear()
            self.cross_entropy[category].clear()
            self.cross_top1[category].clear()
            self.cross_layer[category].clear()
        self.region_tokens = None

    def _capture_region_tokens(self, _module, _inputs, output) -> None:
        if self.enabled and self.region_tokens is None:
            self.region_tokens = output.detach()

    @staticmethod
    def _project_qk(attn, hidden: torch.Tensor, encoder: torch.Tensor | None):
        batch = hidden.shape[0]
        if attn.group_norm is not None:
            hidden = attn.group_norm(hidden.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden)
        source = hidden if encoder is None else encoder
        if encoder is not None and attn.norm_cross:
            source = attn.norm_encoder_hidden_states(source)
        key = attn.to_k(source)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        return query, key

    @staticmethod
    def _weights(attn, hidden, encoder, mask) -> torch.Tensor:
        query, key = AttentionRecorder._project_qk(attn, hidden, encoder)
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * float(
            attn.scale
        )
        if mask is not None:
            prepared = attn.prepare_attention_mask(mask, key.shape[-2], hidden.shape[0])
            prepared = prepared.view(hidden.shape[0], attn.heads, -1, key.shape[-2])
            if prepared.dtype == torch.bool:
                scores = scores.masked_fill(~prepared, -torch.inf)
            else:
                scores = scores + prepared.float()
        return torch.softmax(scores, dim=-1)

    def _make_hook(self, index: int):
        def hook(attn, args, kwargs) -> None:
            if not self.enabled:
                return
            hidden = args[0]
            encoder = kwargs.get("encoder_hidden_states")
            mask = kwargs.get("attention_mask")
            weights = self._weights(attn, hidden, encoder, mask)[0].mean(dim=0)
            action_start = 1 + self.n_tactile
            action_weights = weights[action_start:]
            if encoder is None:
                if not self.n_tactile:
                    return
                self.self_step_slot.append(
                    action_weights[:, 1:action_start].detach()
                )
                self.self_step_group.append(
                    torch.stack(
                        (
                            action_weights[:, :1].sum(dim=-1),
                            action_weights[:, 1:action_start].sum(dim=-1),
                            action_weights[:, action_start:].sum(dim=-1),
                        ),
                        dim=-1,
                    ).detach()
                )
                self.self_layer.append(index)
                return

            category = (
                "text"
                if index % (2 * int(self.action_head.model.attend_text_every_n_blocks)) == 0
                else "vision"
            )
            valid = torch.isfinite(action_weights[0])
            if mask is not None:
                raw_mask = mask
                while raw_mask.ndim > 2:
                    raw_mask = raw_mask.squeeze(1)
                if raw_mask.dtype == torch.bool:
                    valid = raw_mask[0]
                else:
                    valid = raw_mask[0] > -1e3
            selected = action_weights[:, valid]
            selected = selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            entropy = -(selected.clamp_min(1e-12) * selected.clamp_min(1e-12).log()).sum(-1)
            normalized_entropy = entropy / max(math.log(max(selected.shape[-1], 2)), 1e-8)
            bins = []
            for chunk in torch.tensor_split(selected, min(32, selected.shape[-1]), dim=-1):
                bins.append(chunk.sum(dim=-1))
            binned = torch.stack(bins, dim=-1)
            if binned.shape[-1] < 32:
                binned = torch.nn.functional.pad(binned, (0, 32 - binned.shape[-1]))
            self.cross_binned[category].append(binned.detach())
            self.cross_entropy[category].append(normalized_entropy.detach())
            self.cross_top1[category].append(selected.max(dim=-1).values.detach())
            self.cross_layer[category].append(index)

        return hook

    def _slot_region_attention(self) -> torch.Tensor | None:
        if self.region_tokens is None or not self.n_tactile:
            return None
        encoder = self.action_head.tactile_encoder
        aggregator = encoder.aggregator
        region = self.region_tokens
        query = aggregator.query.unsqueeze(0).expand(region.shape[0], -1, -1).to(region.dtype)
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            context = sdpa_kernel([SDPBackend.MATH])
        except ImportError:
            context = nullcontext()
        with torch.inference_mode(), context:
            _value, weights = aggregator.attn(
                query,
                region,
                region,
                need_weights=True,
                average_attn_weights=False,
            )
        return weights[0].mean(dim=0).detach()

    @staticmethod
    def _mean_stack(values: list[torch.Tensor]) -> list:
        if not values:
            return []
        return torch.stack(values).mean(dim=0).float().cpu().numpy().tolist()

    def summary(self) -> dict:
        result = {
            "n_tactile_tokens": self.n_tactile,
            "self_action_to_slot": self._mean_stack(self.self_step_slot),
            "self_action_to_group": self._mean_stack(self.self_step_group),
            "self_layers": sorted(set(self.self_layer)),
            "cross": {},
        }
        for category in ("vision", "text"):
            result["cross"][category] = {
                "action_to_key_bins": self._mean_stack(self.cross_binned[category]),
                "normalized_entropy_per_action_step": self._mean_stack(
                    self.cross_entropy[category]
                ),
                "top1_mass_per_action_step": self._mean_stack(self.cross_top1[category]),
                "layers": sorted(set(self.cross_layer[category])),
            }
        slot_region = self._slot_region_attention()
        result["slot_to_region"] = (
            slot_region.float().cpu().numpy().tolist() if slot_region is not None else []
        )
        result["region_labels"] = list(REGION_LABELS)
        if self.self_step_group:
            group = torch.stack(self.self_step_group).mean(dim=(0, 1))
            tactile_mass = float(group[1].item())
            seq_len = 1 + self.n_tactile + 40
            result["action_to_tactile_mass"] = tactile_mass
            result["action_to_tactile_uniform_mass"] = self.n_tactile / seq_len
            result["action_to_tactile_enrichment"] = tactile_mass / (
                self.n_tactile / seq_len
            )
        return result


def extract_primary_action(action: dict) -> tuple[str, np.ndarray]:
    # The deployed Sonic policy emits a 64-D motion token plus two 7-D hand
    # trajectories.  The motion token is the command consumed by the low-level
    # decoder and is therefore the correct primary action for this VLA analysis.
    candidates = ("motion_token", "action.motion_token", "action.wbc", "wbc", "action")
    for key in candidates:
        if key in action:
            value = np.asarray(action[key], dtype=np.float32)
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.ndim == 2 and value.shape[0] == 40:
                return key, value
    shapes = {key: list(np.asarray(value).shape) for key, value in action.items()}
    raise ValueError(f"no 40-step action found; got {shapes}")


def main() -> int:
    args = parse_args()
    frames = [int(value) for value in args.frames.split(",")]
    phases = [value.strip() for value in args.phases.split(",")]
    if len(frames) != len(phases):
        raise SystemExit("--frames and --phases must have the same number of items")

    dataset = args.dataset.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    parquet, left_video, right_video = source_paths(dataset, args.episode)
    table = pq.read_table(
        parquet,
        columns=[
            "observation.state",
            "observation.projected_gravity",
            "observation.tactile_vest",
            "observation.tactile_left_arm",
            "observation.tactile_right_arm",
            "timestamp",
        ],
    )
    if any(frame < 0 or frame >= table.num_rows for frame in frames):
        raise SystemExit(f"frame outside episode with {table.num_rows} rows")

    from gr00t.policy.gr00t_policy import Gr00tPolicy

    start_load = time.monotonic()
    policy = Gr00tPolicy(
        embodiment_tag="unitree_g1_sonic",
        model_path=str(checkpoint),
        device=args.device,
        strict=True,
    )
    load_seconds = time.monotonic() - start_load
    recorder = AttentionRecorder(policy.model.action_head)
    requires_tactile = bool(policy.requires_tactile)
    gate = None
    if requires_tactile and hasattr(policy.model.action_head, "tactile_input_gate_logit"):
        gate = float(
            torch.sigmoid(policy.model.action_head.tactile_input_gate_logit.detach()).item()
        )

    report = {
        "schema_version": 1,
        "model": args.name,
        "checkpoint": str(checkpoint),
        "dataset": str(dataset),
        "episode": args.episode,
        "seed": args.seed,
        "requires_tactile": requires_tactile,
        "tactile_input_gate": gate,
        "load_seconds": load_seconds,
        "config": {
            "use_tactile_dream": bool(
                getattr(policy.model.action_head, "use_tactile_dream", False)
            ),
            "dream_state": bool(getattr(policy.model.action_head, "dream_state", False)),
            "dream_vision": bool(getattr(policy.model.action_head, "dream_vision", False)),
            "predictor_tactile_source": getattr(
                policy.model.config, "predictor_tactile_source", None
            ),
            "num_inference_timesteps": int(policy.model.action_head.num_inference_timesteps),
            "dit_layers": len(policy.model.action_head.model.transformer_blocks),
        },
        "frames": [],
    }
    primary_action_field = None

    for phase, frame in zip(phases, frames):
        observation, tactile = build_observation(table, frame, left_video, right_video)
        variants = tactile_variants(tactile) if requires_tactile else {"recorded": tactile}
        actions = {}
        inference_seconds = {}
        attention = None
        for variant_name, variant in variants.items():
            request = dict(observation)
            if requires_tactile:
                request["tactile"] = {
                    key: value[None, None].copy() for key, value in variant.items()
                }
            else:
                request.pop("tactile", None)
            policy.reset()
            fixed_seed(args.seed)
            if variant_name == "recorded":
                recorder.reset_records()
            recorder.enabled = variant_name == "recorded"
            begin = time.monotonic()
            action, _info = policy.get_action(request)
            inference_seconds[variant_name] = time.monotonic() - begin
            field, primary = extract_primary_action(action)
            if primary_action_field is None:
                primary_action_field = field
                report["primary_action_field"] = field
                report["primary_action_dim"] = int(primary.shape[-1])
            elif field != primary_action_field:
                raise RuntimeError(
                    f"primary action field changed from {primary_action_field} to {field}"
                )
            actions[variant_name] = primary
            if recorder.enabled:
                recorder.enabled = False
                attention = recorder.summary()

        raw = actions["recorded"]
        tactile_sums = {key: int(value.sum()) for key, value in tactile.items()}
        frame_report = {
            "phase": phase,
            "frame": frame,
            "timestamp": float(table["timestamp"][frame].as_py()),
            "tactile_sum": tactile_sums,
            "tactile_total": int(sum(tactile_sums.values())),
            "tactile_max": {key: int(value.max()) for key, value in tactile.items()},
            "inference_seconds": inference_seconds,
            "raw_chunk": {
                "value_rms": rms(raw),
                "value_rms_per_step": [rms(row) for row in raw],
                "step_rms": rms(np.diff(raw, axis=0)),
                "step_rms_per_transition": [rms(row) for row in np.diff(raw, axis=0)],
                "curvature_rms": rms(np.diff(raw, n=2, axis=0)),
                "curvature_rms_per_step": [rms(row) for row in np.diff(raw, n=2, axis=0)],
            },
            "effects": {
                key: action_effect(raw, value)
                for key, value in actions.items()
                if key != "recorded"
            },
            "attention": attention,
        }
        report["frames"].append(frame_report)

    recorder.close()
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
