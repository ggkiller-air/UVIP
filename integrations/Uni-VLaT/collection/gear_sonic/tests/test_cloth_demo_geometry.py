from __future__ import annotations

import unittest

import numpy as np

from gear_sonic.cloth_demo.geometry import (
    build_open_vest_mesh,
    build_vest_taxel_bindings,
    interpolate_overlay_positions_normals,
)
from gear_sonic.tactile_3d.mapping import (
    Calibration,
    GridTransform,
    channels_for_region,
    flatten,
)


class ClothDemoGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = build_open_vest_mesh()

    def test_default_mesh_has_open_nonduplicated_seam_and_valid_triangles(self) -> None:
        rows, cols = self.mesh.grid_shape
        self.assertEqual((rows, cols), (21, 33))
        self.assertEqual(self.mesh.positions.shape, (693, 3))
        self.assertEqual(self.mesh.triangles.shape, (1280, 3))
        self.assertTrue(np.all(self.mesh.triangles >= 0))
        self.assertLess(int(self.mesh.triangles.max()), len(self.mesh.positions))

        seam_distance = np.linalg.norm(
            self.mesh.positions[0::cols] - self.mesh.positions[cols - 1 :: cols], axis=1
        )
        self.assertTrue(np.all(seam_distance > 0.01))
        seam_columns = self.mesh.triangles % cols
        self.assertFalse(
            np.any(
                np.any(seam_columns == 0, axis=1)
                & np.any(seam_columns == cols - 1, axis=1)
            )
        )

        triangle_nodes = self.mesh.positions[self.mesh.triangles]
        area_vectors = np.cross(
            triangle_nodes[:, 1] - triangle_nodes[:, 0],
            triangle_nodes[:, 2] - triangle_nodes[:, 0],
        )
        self.assertTrue(np.all(np.linalg.norm(area_vectors, axis=1) > 1e-8))

    def test_top_mask_selects_only_last_grid_row(self) -> None:
        rows, cols = self.mesh.grid_shape
        expected = np.arange((rows - 1) * cols, rows * cols)
        np.testing.assert_array_equal(np.flatnonzero(self.mesh.top_mask), expected)
        self.assertEqual(int(self.mesh.top_mask.sum()), cols)
        self.assertTrue(
            np.allclose(
                self.mesh.positions[self.mesh.top_mask, 2],
                self.mesh.positions[self.mesh.top_mask, 2][0],
            )
        )

    def test_taxels_follow_audited_region_order_and_have_valid_bindings(self) -> None:
        bindings = build_vest_taxel_bindings(self.mesh)
        self.assertEqual(len(bindings.regions), 88)
        self.assertEqual(bindings.regions[:48], ("front_chest",) * 48)
        self.assertEqual(bindings.regions[48:], ("back",) * 40)
        expected_channels = flatten(channels_for_region("front_chest")) + flatten(
            channels_for_region("back")
        )
        np.testing.assert_array_equal(bindings.channels, expected_channels)
        np.testing.assert_array_equal(
            bindings.grid_indices[:48],
            [(row, col) for row in range(6) for col in range(8)],
        )
        np.testing.assert_array_equal(
            bindings.grid_indices[48:],
            [(row, col) for row in range(5) for col in range(8)],
        )
        self.assertTrue(np.all((bindings.uv >= 0.0) & (bindings.uv <= 1.0)))
        self.assertTrue(np.all(bindings.triangle_indices < len(self.mesh.triangles)))
        np.testing.assert_allclose(bindings.barycentric.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(bindings.barycentric >= -1e-12))
        np.testing.assert_array_equal(
            bindings.node_indices, self.mesh.triangles[bindings.triangle_indices]
        )

    def test_vest_calibration_changes_channel_order_not_geometry(self) -> None:
        default = build_vest_taxel_bindings(self.mesh)
        calibration = Calibration(
            vest={"front_chest": GridTransform(flip_cols=True)}
        )
        calibrated = build_vest_taxel_bindings(self.mesh, calibration)
        expected_front = flatten(channels_for_region("front_chest", calibration))
        np.testing.assert_array_equal(calibrated.channels[:48], expected_front)
        np.testing.assert_array_equal(calibrated.channels[48:], default.channels[48:])
        np.testing.assert_allclose(calibrated.uv, default.uv)

    def test_overlay_interpolation_recovers_surface_and_outward_normals(self) -> None:
        bindings = build_vest_taxel_bindings(self.mesh)
        positions, normals = interpolate_overlay_positions_normals(
            self.mesh.positions, self.mesh, bindings
        )
        expected = np.sum(
            self.mesh.positions[bindings.node_indices] * bindings.barycentric[..., None],
            axis=1,
        )
        np.testing.assert_allclose(positions, expected, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(positions[:48, 0] > 0.0))
        self.assertTrue(np.all(positions[48:, 0] < 0.0))
        self.assertTrue(np.all(normals[:48, 0] > 0.0))
        self.assertTrue(np.all(normals[48:, 0] < 0.0))

    def test_overlay_translation_moves_positions_without_rotating_normals(self) -> None:
        bindings = build_vest_taxel_bindings(self.mesh)
        positions, normals = interpolate_overlay_positions_normals(
            self.mesh.positions, self.mesh, bindings
        )
        translation = np.array([0.3, -0.2, 1.1])
        moved_positions, moved_normals = interpolate_overlay_positions_normals(
            self.mesh.positions + translation, self.mesh, bindings
        )
        np.testing.assert_allclose(moved_positions, positions + translation, atol=1e-12)
        np.testing.assert_allclose(moved_normals, normals, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
