import unittest

import numpy as np

from gear_sonic.utils.inference.tactile_ablation import (
    arm_grid_to_raw,
    arm_raw_to_grid,
    axial_profile,
    infer_arm_grid_axes,
    make_hug_variants,
    make_variants,
    robust_baseline,
    subtract_baseline,
)


class TactileAblationTest(unittest.TestCase):
    def test_arm_grid_round_trip_and_hardware_order(self):
        raw = np.arange(256, dtype=np.uint8)
        grid = arm_raw_to_grid(raw)
        np.testing.assert_array_equal(grid[0], np.arange(128, 144, dtype=np.uint8))
        np.testing.assert_array_equal(grid[8], np.arange(0, 16, dtype=np.uint8))
        np.testing.assert_array_equal(arm_grid_to_raw(grid), raw)

    def test_baseline_and_deadband_are_non_negative(self):
        frames = np.stack(
            (np.full(256, 4, dtype=np.uint8), np.full(256, 6, dtype=np.uint8))
        )
        baseline = robust_baseline(frames)
        corrected = subtract_baseline(np.full(256, 10, dtype=np.uint8), baseline, deadband=2)
        np.testing.assert_array_equal(corrected, np.full(256, 3, dtype=np.uint8))
        np.testing.assert_array_equal(
            subtract_baseline(np.zeros(256, dtype=np.uint8), baseline),
            np.zeros(256, dtype=np.uint8),
        )

    def test_axial_profile_uses_verified_circular_column_axis(self):
        grid = np.zeros((16, 16), dtype=np.uint8)
        grid[2:5, 6:10] = 80
        expected = axial_profile(grid)
        for shift in (1, 7, 15):
            np.testing.assert_array_equal(axial_profile(np.roll(grid, shift, axis=1)), expected)

    def test_variants_change_only_the_documented_stream(self):
        tactile = {
            "vest": np.arange(256, dtype=np.uint8),
            "left_arm": np.full(256, 7, dtype=np.uint8),
            "right_arm": np.arange(255, -1, -1, dtype=np.uint8),
        }
        variants = make_variants(
            tactile,
            vest_baseline=np.zeros(256),
            right_baseline=np.zeros(256),
        )
        np.testing.assert_array_equal(variants["raw"]["vest"], tactile["vest"])
        self.assertFalse(variants["right_only"]["left_arm"].any())
        np.testing.assert_array_equal(
            variants["right_row_roll_4"]["left_arm"], tactile["left_arm"]
        )
        self.assertFalse(variants["zero_all"]["right_arm"].any())
        np.testing.assert_array_equal(variants["vest_right"]["vest"], tactile["vest"])
        self.assertFalse(variants["vest_right"]["left_arm"].any())
        self.assertTrue(variants["vest_right_denoised"]["vest"].any())

    def test_axis_inference_identifies_rows_as_circular(self):
        baseline = np.zeros(256, dtype=np.uint8)

        def contact(row, col):
            grid = np.zeros((16, 16), dtype=np.uint8)
            grid[row, col] = 100
            return arm_grid_to_raw(grid)

        result = infer_arm_grid_axes(
            baseline,
            contact(2, 2),
            contact(2, 12),
            contact(3, 7),
            contact(11, 7),
        )
        self.assertEqual(result["axial_axis"], "cols")
        self.assertEqual(result["circular_axis"], "rows")
        self.assertGreater(result["confidence_margin_cells"], 5.0)

    def test_hug_variants_isolate_and_shift_both_sleeves(self):
        tactile = {
            "vest": np.arange(256, dtype=np.uint8),
            "left_arm": np.arange(256, dtype=np.uint8),
            "right_arm": np.arange(255, -1, -1, dtype=np.uint8),
        }
        variants = make_hug_variants(
            tactile,
            baselines={key: np.zeros(256) for key in tactile},
        )
        self.assertFalse(variants["vest_only"]["left_arm"].any())
        self.assertFalse(variants["arms_only"]["vest"].any())
        np.testing.assert_array_equal(
            variants["swap_arms"]["left_arm"], tactile["right_arm"]
        )
        np.testing.assert_array_equal(
            arm_raw_to_grid(variants["left_arm_col_roll_4"]["left_arm"]),
            np.roll(arm_raw_to_grid(tactile["left_arm"]), 4, axis=1),
        )
        np.testing.assert_array_equal(
            variants["right_arm_row_roll_8"]["left_arm"], tactile["left_arm"]
        )
        self.assertIn("denoised_all", variants)


if __name__ == "__main__":
    unittest.main()
