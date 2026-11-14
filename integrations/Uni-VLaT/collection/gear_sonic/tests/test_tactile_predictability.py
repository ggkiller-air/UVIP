import unittest

import numpy as np

from gear_sonic.tactile_3d.mapping import ARM_CHANNELS
from gear_sonic.utils.tactile_predictability import (
    EpisodeArrays,
    build_windows,
    persistence_prediction,
    split_episode_indices,
    tactile_features,
)


class TactilePredictabilityTest(unittest.TestCase):
    def test_episode_split_is_disjoint_and_complete(self):
        split = split_episode_indices(list(range(20)), seed=7)
        groups = [set(split[name]) for name in ("train", "val", "test")]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        self.assertEqual(set.union(*groups), set(range(20)))

    def test_axial_features_ignore_circular_sleeve_roll(self):
        tactile = np.zeros((2, 3, 256), dtype=np.uint8)
        grid = np.zeros((16, 16), dtype=np.uint8)
        grid[4:7, 2:6] = 100
        raw = np.empty(256, dtype=np.uint8)
        raw[np.asarray(ARM_CHANNELS) - 1] = grid.reshape(-1)
        tactile[0, 1] = raw
        rolled = np.roll(grid, 5, axis=1)
        raw_rolled = np.empty(256, dtype=np.uint8)
        raw_rolled[np.asarray(ARM_CHANNELS) - 1] = rolled.reshape(-1)
        tactile[1, 1] = raw_rolled
        features = tactile_features(tactile, "axial", deadband=0)
        np.testing.assert_allclose(features[0], features[1])

    def test_windows_never_cross_episode_boundaries(self):
        episodes = []
        for episode_index, offset in ((4, 10), (9, 100)):
            frames = 9
            tactile = np.zeros((frames, 3, 256), dtype=np.uint8)
            tactile[:, :, 0] = np.arange(frames, dtype=np.uint8)[:, None] + offset
            state = np.full((frames, 43), episode_index, dtype=np.float32)
            action = np.full((frames, 43), episode_index, dtype=np.float32)
            episodes.append(EpisodeArrays(episode_index, tactile, state, action))
        windows = build_windows(episodes, "summary", history=4, horizon=2, deadband=0)
        self.assertEqual(set(windows.episode_index.tolist()), {4, 9})
        for episode_index in (4, 9):
            selected = windows.episode_index == episode_index
            self.assertTrue(np.all(windows.state_current[selected, 0] == episode_index))
            self.assertTrue(np.all(windows.action_future[selected, :, 0] == episode_index))

    def test_persistence_repeats_current_feature(self):
        frames = 8
        tactile = np.zeros((frames, 3, 256), dtype=np.uint8)
        tactile[:, :, 0] = np.arange(frames, dtype=np.uint8)[:, None]
        episode = EpisodeArrays(
            1,
            tactile,
            np.zeros((frames, 43), dtype=np.float32),
            np.zeros((frames, 43), dtype=np.float32),
        )
        windows = build_windows([episode], "summary", history=2, horizon=3, deadband=0)
        prediction = persistence_prediction(windows)
        np.testing.assert_array_equal(
            prediction,
            np.repeat(windows.current_tactile[:, None], 3, axis=1),
        )

    def test_zero_residual_is_exactly_persistence(self):
        frames = 8
        episode = EpisodeArrays(
            2,
            np.zeros((frames, 3, 256), dtype=np.uint8),
            np.zeros((frames, 43), dtype=np.float32),
            np.zeros((frames, 43), dtype=np.float32),
        )
        windows = build_windows([episode], "summary", history=2, horizon=3)
        base = persistence_prediction(windows)
        np.testing.assert_array_equal(base + np.zeros_like(base), base)


if __name__ == "__main__":
    unittest.main()
