"""Local, single-observation inference. No socket, SDK, camera or joint commands."""

import argparse
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import load_file

from check import check, check_sources, read


def array(obs, name, shape, dtype=np.float32):
    x = np.asarray(obs[name])
    if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
        raise ValueError(
            f"{name} needs finite {dtype} {shape}, got {x.dtype} {x.shape}"
        )
    return x


def bounds(stats):
    return tuple(np.asarray(stats[k], dtype=np.float32) for k in ("q01", "q99"))


def normalize(x, stats):
    lo, hi = bounds(stats)
    return np.clip(2 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1, -1, 1)


def load_weights(epoch, model, trex):
    mapping = read(epoch / "model.safetensors.index.json")["weight_map"]
    sd = {}
    for name in sorted(set(mapping.values())):
        shard = load_file(epoch / name)
        if set(shard) != {k for k, file in mapping.items() if file == name}:
            raise ValueError(f"Invalid weight map for {name}")
        sd.update(shard)
    if trex:
        shared = load_file(epoch.parent / "frozen.safetensors")
        if sd.keys() & shared.keys():
            raise ValueError("Duplicate frozen tensors")
        sd.update(shared)
    model.load_state_dict(sd, assign=True, strict=True)
    if any(t.is_meta for t in model.buffers()):
        raise ValueError("Uninitialized model buffer")


class Policy:
    def __init__(self, epoch, device):
        epoch = Path(epoch).resolve()
        check_sources()
        self.cfg = check(epoch)
        self.device = torch.device(device)
        self.stats = self.cfg["normalization"]
        self.trex = self.cfg["model"] == "trex"
        if self.trex:
            from trex import Trex

            self.model = Trex(epoch.parent)
        else:
            import sentencepiece

            from pi05 import Pi05

            self.sp = sentencepiece.SentencePieceProcessor(
                model_file=str(epoch.parent / self.cfg["tokenizer"])
            )
            with torch.device("meta"):
                self.model = Pi05()
            self.model.vision_tower.vision_model.embeddings.position_ids = torch.arange(
                256
            )[None]
        load_weights(epoch, self.model, self.trex)
        # Preserve FP32 VQ and rotary buffers.
        self.model.eval().to(self.device)

    def tensor(self, x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def decode(self, prediction):
        y = prediction.float().cpu().numpy()
        lo, hi = bounds(self.stats["action"])
        actions = lo + (y + 1) * 0.5 * (hi - lo)
        if actions.shape != (16, 29) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        return actions

    @torch.inference_mode()
    def fast(self, snapshot, obs):
        """T-Rex only. Hardware order in, training order after normalization."""
        if not self.trex:
            raise ValueError("Only T-Rex supports fast updates")
        idx = self.cfg["finger_order"]
        history = array(obs, "history", (16, 5, 6))
        deform = array(obs, "deform", (5, 240, 240), np.uint8)
        f6 = normalize(history[-1], self.stats["f6"])
        return self.decode(
            self.model.fast(
                snapshot,
                self.tensor(f6[idx][None]),
                self.tensor(history[:, idx][None]),
                self.tensor(deform[idx][None, :, None]).float() / 255,
            )
        )

    @torch.inference_mode()
    def slow(self, obs):
        """T-Rex only. Begin a new observation chunk."""
        if not self.trex:
            raise ValueError("Only T-Rex supports slow snapshots")
        return self.model.slow(self.images(obs), self.cfg["instruction"])

    def images(self, obs):
        return [array(obs, key, (360, 640, 3), np.uint8) for key in self.cfg["cameras"]]

    @torch.inference_mode()
    def predict(self, obs):
        if self.trex:
            return self.fast(self.slow(obs), obs)

        import cv2

        images = []
        for frame in self.images(obs):
            img = cv2.resize(frame, (224, 126), interpolation=cv2.INTER_AREA)
            images.append(np.pad(img, ((49, 49), (0, 0), (0, 0))))
        state = normalize(array(obs, "state", (29,)), self.stats["state"])
        f6 = normalize(array(obs, "f6", (5, 6)), self.stats["f6"])
        bins = (
            np.digitize(
                np.concatenate([state, f6.ravel()]), np.linspace(-1, 1, 257)[:-1]
            )
            - 1
        )
        text = self.cfg["instruction"].strip().replace("_", " ").replace("\n", " ")
        prompt = (
            "Task: " + text + ", State: " + " ".join(map(str, bins)) + ";\nAction: "
        )
        ids = self.sp.encode(prompt, add_bos=True)
        if len(ids) > 288:
            raise ValueError("Unexpected input length")
        return self.decode(
            self.model.sample(
                self.tensor(np.stack(images)), torch.tensor([ids], device=self.device)
            )
        )


def synthetic(cfg):
    obs = {key: np.zeros((360, 640, 3), np.uint8) for key in cfg["cameras"]}
    if cfg["model"] == "trex":
        obs.update(
            history=np.zeros((16, 5, 6), np.float32),
            deform=np.zeros((5, 240, 240), np.uint8),
        )
    else:
        obs.update(state=np.zeros(29, np.float32), f6=np.zeros((5, 6), np.float32))
    return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--observation", type=Path, help="Aligned .npz in hardware order"
    )
    source.add_argument("--smoke", action="store_true", help="Synthetic inputs only")
    args = parser.parse_args()
    torch.manual_seed(0)
    policy = Policy(args.epoch, args.device)
    if args.smoke:
        obs = synthetic(policy.cfg)
        if policy.trex:
            snapshot = policy.slow(obs)
            output = policy.fast(snapshot, obs)
            np.testing.assert_allclose(output, policy.fast(snapshot, obs), atol=1e-4)
        else:
            output = policy.predict(obs)
    else:
        with np.load(args.observation, allow_pickle=False) as obs:
            output = policy.predict(obs)
    print(
        policy.cfg["task"],
        policy.cfg["model"],
        args.epoch.name,
        "finite action chunk",
        output.shape,
        "rad",
        "offline only",
    )
