import torch

from gr00t.data.tactile_layout import get_region_sizes, get_valid_idx
from gr00t.model.modules.tactile_encoder import TactileEncoder


def make_encoder(circular_axis="rows", representation="vest_right_axial_profile"):
    return TactileEncoder(
        raw_dim=768,
        valid_idx=get_valid_idx(),
        region_sizes=get_region_sizes(),
        embed_dim=32,
        num_tokens=2,
        hidden_dim=16,
        region_scales=[64.0] * 8,
        region_mask=[1.0] * 6 + [0.0, 1.0],
        representation=representation,
        circular_axis=circular_axis,
        axial_top_k=3,
    )


def raw_with_right_grid(grid):
    raw = torch.zeros(1, 768)
    arm_order = torch.cat((torch.arange(128, 256), torch.arange(0, 128)))
    right = torch.zeros(256)
    right[arm_order] = grid.reshape(-1)
    raw[:, 512:] = right
    return raw


def raw_with_bilateral_grids(left_grid, right_grid, vest_value=0):
    raw = torch.full((1, 768), float(vest_value))
    arm_order = torch.cat((torch.arange(128, 256), torch.arange(0, 128)))
    left = torch.zeros(256)
    right = torch.zeros(256)
    left[arm_order] = left_grid.reshape(-1)
    right[arm_order] = right_grid.reshape(-1)
    raw[:, 256:512] = left
    raw[:, 512:] = right
    return raw


def test_verified_right_axial_profile_is_invariant_to_circular_col_roll():
    encoder = make_encoder("cols")
    grid = torch.zeros(16, 16)
    grid[2:5, 6:10] = 40
    expected = encoder.select_and_normalize(raw_with_right_grid(grid))
    assert expected.shape == (1, 146)
    for shift in (1, 7, 15):
        actual = encoder.select_and_normalize(
            raw_with_right_grid(torch.roll(grid, shift, dims=1))
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_verified_right_axial_profile_preserves_row_axis():
    encoder = make_encoder("cols")
    first = torch.zeros(16, 16)
    first[2, :] = 50
    second = torch.zeros(16, 16)
    second[9, :] = 50
    a = encoder.select_and_normalize(raw_with_right_grid(first))
    b = encoder.select_and_normalize(raw_with_right_grid(second))
    assert not torch.equal(a, b)


def test_vest_right_axial_profile_keeps_vest_but_ignores_left_arm():
    encoder = make_encoder("cols")
    raw = raw_with_right_grid(torch.eye(16) * 30)
    changed_left = raw.clone()
    changed_left[:, 256:512] = torch.randint(
        0, 256, (1, 256), dtype=torch.int64
    ).float()
    torch.testing.assert_close(
        encoder.select_and_normalize(raw),
        encoder.select_and_normalize(changed_left),
        rtol=0,
        atol=0,
    )
    changed_vest = raw.clone()
    changed_vest[:, get_valid_idx()[0]] = 60
    assert not torch.equal(
        encoder.select_and_normalize(raw),
        encoder.select_and_normalize(changed_vest),
    )


def test_legacy_right_only_profile_remains_available():
    encoder = make_encoder("cols", representation="right_axial_profile")
    selected = encoder.select_and_normalize(raw_with_right_grid(torch.eye(16) * 30))
    assert selected.shape == (1, 34)


def make_bilateral_encoder(**kwargs):
    return TactileEncoder(
        raw_dim=768,
        valid_idx=get_valid_idx(),
        region_sizes=get_region_sizes(),
        embed_dim=32,
        num_tokens=2,
        hidden_dim=16,
        region_scales=[64.0] * 8,
        region_mask=[1.0] * 8,
        representation="vest_bilateral_axial_profile",
        circular_axis="cols",
        axial_top_k=3,
        **kwargs,
    )


def test_bilateral_profile_is_invariant_to_each_sleeve_circular_roll():
    encoder = make_bilateral_encoder().eval()
    left = torch.zeros(16, 16)
    right = torch.zeros(16, 16)
    left[2:5, 1:4] = 40
    right[10:13, 8:14] = 55
    expected = encoder.select_and_normalize(
        raw_with_bilateral_grids(left, right, vest_value=7)
    )
    assert expected.shape == (1, 180)
    for left_shift, right_shift in ((1, 5), (7, 11), (15, 2)):
        actual = encoder.select_and_normalize(
            raw_with_bilateral_grids(
                torch.roll(left, left_shift, dims=1),
                torch.roll(right, right_shift, dims=1),
                vest_value=7,
            )
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bilateral_profile_preserves_each_sleeve_axial_axis_and_vest():
    encoder = make_bilateral_encoder().eval()
    left = torch.zeros(16, 16)
    right = torch.zeros(16, 16)
    left[2, :] = 40
    right[12, :] = 50
    first = encoder.select_and_normalize(
        raw_with_bilateral_grids(left, right, vest_value=7)
    )
    second = encoder.select_and_normalize(
        raw_with_bilateral_grids(torch.roll(left, 3, dims=0), right, vest_value=9)
    )
    assert not torch.equal(first[:, :112], second[:, :112])
    assert not torch.equal(first[:, 112:146], second[:, 112:146])
    torch.testing.assert_close(first[:, 146:], second[:, 146:], rtol=0, atol=0)


def test_bilateral_profile_shares_left_and_right_encoder_weights():
    encoder = make_bilateral_encoder()
    assert encoder.per_region.shared_tail_count == 2
    assert len(encoder.per_region.branches) == 7
    profile = torch.rand(4, 34)
    left_token = encoder.per_region.branches[-1](profile)
    right_token = encoder.per_region.branches[-1](profile)
    torch.testing.assert_close(left_token, right_token, rtol=0, atol=0)


def test_bilateral_training_augmentation_is_disabled_in_eval():
    encoder = make_bilateral_encoder(
        axial_shift_max=2,
        device_dropout_prob=0.2,
    ).eval()
    raw = torch.full((2, 768), 40.0)
    first = encoder.select_and_normalize(raw)
    second = encoder.select_and_normalize(raw)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_bilateral_cnn_uses_one_shared_arm_encoder():
    encoder = make_bilateral_encoder(
        axial_encoder_type="cnn1d",
        axial_cnn_channels=8,
        axial_cnn_bins=4,
    ).eval()
    assert encoder.per_region.region_sizes == [48, 40, 8, 4, 8, 4, 34, 34]
    profile = torch.rand(3, 34)
    left_token = encoder.per_region._encode_arm(profile)
    right_token = encoder.per_region._encode_arm(profile)
    torch.testing.assert_close(left_token, right_token, rtol=0, atol=0)


def test_bilateral_cnn_forward_shape():
    encoder = make_bilateral_encoder(
        axial_encoder_type="cnn1d",
        axial_cnn_channels=8,
        axial_cnn_bins=4,
    ).eval()
    raw = torch.full((2, 768), 20.0)
    tokens = encoder(raw)
    assert tokens.shape == (2, 2, 32)


def make_back_global_encoder():
    return TactileEncoder(
        raw_dim=768,
        valid_idx=get_valid_idx(),
        region_sizes=get_region_sizes(),
        embed_dim=32,
        num_tokens=2,
        hidden_dim=16,
        deadband=2.0,
        region_scales=[16.0, 35.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0],
        region_mask=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        representation="vest_back_global_profile",
        axial_top_k=3,
    )


def raw_with_back(values):
    raw = torch.zeros(1, 768)
    back_indices = get_valid_idx()[48:88]
    raw[:, back_indices] = values.reshape(1, 40)
    return raw


def test_back_global_profile_is_position_invariant_and_four_dimensional():
    encoder = make_back_global_encoder().eval()
    values = torch.arange(40, dtype=torch.float32)
    expected = encoder.select_and_normalize(raw_with_back(values))
    actual = encoder.select_and_normalize(raw_with_back(values.flip(0)))
    assert expected.shape == (1, 4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_back_global_profile_ignores_every_non_back_region():
    encoder = make_back_global_encoder().eval()
    raw = raw_with_back(torch.full((40,), 20.0))
    changed = raw.clone()
    changed[:, :256] = 255.0
    changed[:, get_valid_idx()[48:88]] = raw[:, get_valid_idx()[48:88]]
    changed[:, 256:] = 255.0
    torch.testing.assert_close(
        encoder.select_and_normalize(changed),
        encoder.select_and_normalize(raw),
        rtol=0,
        atol=0,
    )
