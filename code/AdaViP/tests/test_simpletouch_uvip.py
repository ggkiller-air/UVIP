"""Policy preservation, gradient isolation, prompt ablation and exact resume."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adavip.simpletouch.modulation import GROUPS, WIDTHS, UtilityModulation, LoRALinear
from adavip.simpletouch import runtime as rt


def inputs():
    torch.manual_seed(12)
    tokens = {name: torch.randn(2, 3, width) for name,width in zip(GROUPS,WIDTHS)}
    masks = {name: torch.ones(2, 3, dtype=torch.bool) for name in GROUPS}
    masks["V2"][:] = False
    return tokens, masks


def test_identity_and_absent_tokens():
    tokens, masks = inputs()
    module = UtilityModulation()
    result, utility = module(tokens, masks)
    assert utility.shape == (2, 8)
    for name in ("V1", "T1", "T2"):
        torch.testing.assert_close(result[name], tokens[name], rtol=0, atol=0)
    assert torch.count_nonzero(result["V2"]) == 0
    with torch.no_grad():
        module.film["V2"].bias.fill_(3)
    result, _ = module(tokens, masks)
    assert torch.count_nonzero(result["V2"]) == 0


def test_utility_and_action_gradient_isolation():
    tokens, masks = inputs()
    module = UtilityModulation()
    _, utility = module(tokens, masks)
    utility.square().sum().backward()
    for name, parameter in module.named_parameters():
        assert (parameter.grad is not None) == name.startswith("utility_predictor.")
    module.zero_grad(set_to_none=True)
    result, _ = module(tokens, masks)
    result["T1"].square().mean().backward()
    assert module.film["T1"].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in module.utility_predictor.parameters())


def test_zero_lora_preserves_bfloat16_linear():
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 32).to(torch.bfloat16)
    x = torch.randn(2, 7, 16, dtype=torch.bfloat16)
    expected = base(x)
    adapter = LoRALinear(base, rank=4)
    torch.testing.assert_close(adapter(x), expected, rtol=0, atol=0)
    adapter(x).float().square().mean().backward()
    assert adapter.lora_b.grad.abs().sum() > 0
    assert base.weight.grad is None


def test_checkpoint_retention_and_rng(tmp_path):
    torch.manual_seed(7)
    np.random.seed(7)
    state = rt.rng_state()
    rt.save_checkpoint(tmp_path, {"step": 1000, "rng": state}, "action_step_0001000.pt")
    rt.save_checkpoint(tmp_path, {"step": 1100})
    assert torch.load(tmp_path/"action_step_0001000.pt", weights_only=False)["step"] == 1000
    assert torch.load(tmp_path/"latest.pt", weights_only=False)["step"] == 1100
    expected = torch.randn(10), np.random.randn(10)
    rt.restore_rng(state)
    torch.testing.assert_close(torch.randn(10), expected[0], rtol=0, atol=0)
    np.testing.assert_array_equal(np.random.randn(10), expected[1])


def test_epoch_complete_and_resumable():
    from adavip.simpletouch.data import EpochCursor
    cursor = EpochCursor(135, 64, 42)
    batches = [cursor.take() for _ in range(3)]
    assert list(map(len, batches)) == [64, 64, 7]
    assert sorted(np.concatenate(batches).tolist()) == list(range(135))
    restored = EpochCursor(**cursor.state_dict())
    for _ in range(5):
        left, right = cursor.take_full(), restored.take_full()
        assert len(left) == 64
        np.testing.assert_array_equal(left, right)


def test_native_lora_mlp_identity():
    from adavip.simpletouch.native_imports import initialize
    initialize()
    from rlinf.models.embodiment.openpi_pytorch.pi0_model.gemma import FeedForward
    from adavip.simpletouch.modulation import LoRAFeedForward
    base = FeedForward(16, 32).to(torch.bfloat16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    adapter = LoRAFeedForward(base, rank=4)
    torch.testing.assert_close(adapter(x), base(x), rtol=0, atol=0)
    adapter(x).float().square().mean().backward()
    assert all(p.grad is not None for p in adapter.lora_b)
    assert all(p.grad is None for p in base.parameters())


def test_real_tokenizer_separates_state_and_language():
    from adavip.simpletouch.data import prompt_spans
    from rlinf.data.datasets.openpi_pytorch.univtac.univtac_sft_data_loader import _PaligemmaTokenizer
    path = Path("/public/home/wangzihao/.cache/openpi/big_vision/paligemma_tokenizer.model")
    if not path.is_file():
        pytest.skip("Released tokenizer unavailable")
    tokenizer = _PaligemmaTokenizer(str(path), 200)
    state = np.array([-.5, 0, .2, 1, -1, .9, .3, .1], dtype=np.float32)
    prompt = "insert the stick to the hole."
    tokens, valid = tokenizer.tokenize(prompt, state)
    p, l = prompt_spans(tokenizer, prompt, state, tokens)
    assert p.any() and l.any() and not (p & l).any()
    assert not ((p | l) & ~valid).any()
    changed = state.copy()
    changed[:] = -.9
    other, _ = tokenizer.tokenize(prompt, changed)
    p2, l2 = prompt_spans(tokenizer, prompt, changed, other)
    np.testing.assert_array_equal(tokens[l], other[l2])
