"""Official task camera selection must preserve native language and positions."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("openpi.models_pytorch.ftp1_pytorch")
from adavip.ftp1.integration import FTP1UViP
from adavip.ftp1.modulation import FTP1UtilityModulation


@pytest.mark.parametrize("camera_count", [1, 2])
@pytest.mark.parametrize("enabled", [False, True])
def test_native_layout_and_absent_wrist(camera_count, enabled):
    torch.manual_seed(11)
    model = FTP1UViP.__new__(FTP1UViP)
    torch.nn.Module.__init__(model)
    model.state_input_mode = "adarms"
    model._image_tokens_per_image = 3
    model.presence = None
    model.uvip_enabled = enabled
    model.uvip = FTP1UtilityModulation()
    prefix = torch.randn(2, camera_count * 3 + 5, 2048)
    mask = torch.ones(prefix.shape[:2], dtype=torch.bool)
    mask[:, -1] = False
    attention = torch.zeros_like(mask)
    tactile = torch.randn(2, 2, 512)
    tactile_mask = torch.ones(2, 2, dtype=torch.bool)
    state = torch.randn(2, 1, 1024)
    state_mask = torch.ones(2, 1, dtype=torch.bool)
    args = ([object()] * camera_count,)
    model._raw_features = (
        args, (prefix, mask, attention), (tactile, tactile_mask),
        (state, state, state_mask, torch.zeros_like(state_mask)),
    )
    seen = {}

    def capture(module, inputs):
        tokens, masks = inputs
        seen.update(tokens=tokens, masks=masks)

    model.uvip.register_forward_pre_hook(capture)
    assert model._preprocess_observation(None, train=False) is args
    (actual, actual_mask, actual_attention), (actual_tactile, _), _ = model._prepared
    torch.testing.assert_close(actual, prefix.masked_fill(~mask[..., None], 0), rtol=0, atol=0)
    torch.testing.assert_close(actual_tactile, tactile, rtol=0, atol=0)
    assert torch.equal(actual_mask, mask)
    assert actual_attention is attention
    if enabled:
        assert seen["tokens"]["V2"].shape[1] == (camera_count - 1) * 3
        torch.testing.assert_close(seen["tokens"]["L"], prefix[:, camera_count * 3:])
        assert torch.isfinite(model.last_utility).all()
        if camera_count == 1:
            assert not seen["masks"]["V2"].any()
    else:
        assert model.last_utility is None
