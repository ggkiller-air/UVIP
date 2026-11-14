from __future__ import annotations

import unittest

import numpy as np

from gear_sonic.cloth_demo.geometry import build_open_vest_mesh, build_vest_taxel_bindings
from gear_sonic.cloth_demo.overlay import (
    GARMENT_TAXEL_COUNT,
    TORSO_TAXEL_COUNT,
    build_overlay_frame,
    build_quad_vertices,
    build_vertex_heat,
)
from gear_sonic.tactile_3d.heat_style import HeatStyle


class ClothDemoOverlayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = build_open_vest_mesh()
        self.bindings = build_vest_taxel_bindings(self.mesh)

    def test_quad_vertices_have_expected_centers_normals_and_winding(self) -> None:
        centers = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
        normals = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
        points, vertex_normals = build_quad_vertices(
            centers, normals, half_extent=(0.2, 0.1), surface_offset=0.03
        )
        quads = points.reshape(-1, 4, 3)
        unit_normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        np.testing.assert_allclose(quads.mean(axis=1), centers + 0.03 * unit_normals)
        np.testing.assert_allclose(vertex_normals, np.repeat(unit_normals, 4, axis=0))
        face_normals = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 1])
        self.assertTrue(np.all(np.sum(face_normals * unit_normals, axis=1) > 0.0))

    def test_heat_uses_one_based_channels_and_keeps_inactive_underlay(self) -> None:
        style = HeatStyle(noise_floor=0.0, saturation=64.0)
        values = np.zeros(256)
        first_channel = int(self.bindings.channels[0])
        values[first_channel - 1] = 64.0
        colors, opacities = build_vertex_heat(
            self.bindings,
            values,
            heat_style=style,
            inactive_opacity=0.2,
            active_opacity=0.95,
        )

        np.testing.assert_allclose(colors[:4], [style.color(64.0)] * 4)
        np.testing.assert_allclose(opacities[:4], 0.95)
        np.testing.assert_allclose(colors[4:8], [(0.040, 0.025, 0.100)] * 4)
        np.testing.assert_allclose(opacities[4:8], 0.2)

    def test_overlay_frame_is_one_mesh_with_88_render_quads(self) -> None:
        values = np.arange(256, dtype=np.float64)
        frame = build_overlay_frame(self.mesh.positions, self.mesh, self.bindings, values)
        self.assertEqual(TORSO_TAXEL_COUNT, 88)
        self.assertEqual(GARMENT_TAXEL_COUNT, 624)
        self.assertEqual(frame.points.shape, (88 * 4, 3))
        self.assertEqual(frame.normals.shape, (88 * 4, 3))
        self.assertEqual(frame.colors.shape, (88 * 4, 3))
        self.assertEqual(frame.opacities.shape, (88 * 4,))
        self.assertTrue(np.all(np.isfinite(frame.points)))
        np.testing.assert_allclose(np.linalg.norm(frame.normals, axis=1), 1.0)

    def test_heat_rejects_wrong_or_nonfinite_raw_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "256 finite"):
            build_vertex_heat(self.bindings, np.zeros(255))
        values = np.zeros(256)
        values[0] = np.nan
        with self.assertRaisesRegex(ValueError, "256 finite"):
            build_vertex_heat(self.bindings, values)


if __name__ == "__main__":
    unittest.main()
