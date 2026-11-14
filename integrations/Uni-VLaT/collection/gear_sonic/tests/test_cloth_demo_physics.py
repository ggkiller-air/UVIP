from __future__ import annotations

import unittest

import numpy as np

from gear_sonic.cloth_demo.physics import (
    build_torso_hull,
    point_to_triangle_mesh_distance,
    torso_node_clearance,
)


class ClothDemoPhysicsGeometryTests(unittest.TestCase):
    def test_torso_hull_is_closed_and_non_degenerate(self) -> None:
        hull = build_torso_hull(segments=32)
        self.assertEqual(hull.points.shape, (66, 3))
        self.assertEqual(hull.triangles.shape, (128, 3))
        triangles = hull.points[hull.triangles]
        areas = np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        self.assertTrue(np.all(areas > 1.0e-8))
        edges = np.sort(
            np.concatenate(
                (
                    hull.triangles[:, (0, 1)],
                    hull.triangles[:, (1, 2)],
                    hull.triangles[:, (2, 0)],
                )
            ),
            axis=1,
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))

    def test_clearance_has_expected_sign_and_taper(self) -> None:
        hull = build_torso_hull()
        points = np.asarray(
            (
                (0.0, 0.0, hull.z_bottom),
                (hull.bottom_axes[0], 0.0, hull.z_bottom),
                (hull.top_axes[0] + 0.02, 0.0, hull.z_top),
            )
        )
        clearance = torso_node_clearance(points, hull)
        self.assertLess(clearance[0], 0.0)
        self.assertAlmostEqual(clearance[1], 0.0, places=12)
        self.assertGreater(clearance[2], 0.0)

    def test_point_to_triangle_distance_covers_face_edge_and_vertex(self) -> None:
        nodes = np.asarray(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        )
        triangles = np.asarray(((0, 1, 2),))
        cases = (
            ((0.25, 0.25, 2.0), 2.0),
            ((0.5, -1.0, 0.0), 1.0),
            ((-1.0, 0.0, 0.0), 1.0),
        )
        for point, expected in cases:
            with self.subTest(point=point):
                self.assertAlmostEqual(
                    point_to_triangle_mesh_distance(point, nodes, triangles), expected
                )


if __name__ == "__main__":
    unittest.main()
