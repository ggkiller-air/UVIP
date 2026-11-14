from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from gear_sonic.tactile_3d.mapping import (
    ARM_CHANNELS,
    Calibration,
    GridTransform,
    VEST_REGIONS,
    apply_grid_transform,
    channels_for_region,
    flatten,
    sleeve_channel_grid,
)


class MappingTests(unittest.TestCase):
    def test_vest_is_112_unique_in_range(self) -> None:
        values = [channel for region in VEST_REGIONS for channel in region.channels]
        self.assertEqual(len(values), 112)
        self.assertEqual(len(set(values)), 112)
        self.assertTrue(all(1 <= channel <= 256 for channel in values))

    def test_vest_reference_sentinels(self) -> None:
        front = channels_for_region("front_chest")
        back = channels_for_region("back")
        self.assertEqual((front[0][0], front[0][-1], front[-1][0], front[-1][-1]), (195, 51, 200, 56))
        self.assertEqual((back[0][0], back[0][-1], back[-1][0], back[-1][-1]), (58, 202, 62, 206))
        self.assertEqual(flatten(channels_for_region("right_arm")), [177, 162, 146, 130, 178, 161, 145, 129])

    def test_sleeve_is_full_permutation(self) -> None:
        self.assertEqual(len(ARM_CHANNELS), 256)
        self.assertEqual(sorted(ARM_CHANNELS), list(range(1, 257)))
        grid = sleeve_channel_grid("left")
        self.assertEqual(grid[0], list(range(129, 145)))
        self.assertEqual(grid[7][-1], 256)
        self.assertEqual(grid[8][0], 1)
        self.assertEqual(grid[-1][-1], 128)

    def test_left_and_right_have_same_electrical_layout(self) -> None:
        self.assertEqual(sleeve_channel_grid("left"), sleeve_channel_grid("right"))

    def test_calibration_transform_is_explicit_and_invertible(self) -> None:
        original = [[1, 2, 3], [4, 5, 6]]
        transformed = apply_grid_transform(original, GridTransform(True, True, 1))
        self.assertEqual(transformed, [[3, 2, 1], [6, 5, 4]])
        self.assertEqual(sorted(flatten(transformed)), sorted(flatten(original)))

    def test_load_calibration(self) -> None:
        payload = {
            "vest": {"front_chest": {"flip_cols": True}},
            "left_sleeve": {"flip_cols": True, "row_shift": 3},
            "right_sleeve": {"flip_rows": True},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            calibration = Calibration.load(path)
        self.assertTrue(calibration.vest["front_chest"].flip_cols)
        self.assertEqual(calibration.left_sleeve.row_shift, 3)
        self.assertTrue(calibration.right_sleeve.flip_rows)


if __name__ == "__main__":
    unittest.main()
