"""NumPy-only geometry for a deformable torso vest and its tactile overlay.

The mesh uses local robot coordinates: ``+x`` is front, ``+y`` is the
wearer's left, and ``+z`` is up.  Its open seam defaults to the wearer's
right side so both the chest and back sensor grids remain continuous.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from gear_sonic.tactile_3d.mapping import (
    DEFAULT_CALIBRATION,
    Calibration,
    channels_for_region,
    flatten,
)


@dataclass(frozen=True)
class SurfaceMesh:
    positions: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    top_mask: np.ndarray
    grid_shape: tuple[int, int]
    theta_start: float
    theta_span: float


@dataclass(frozen=True)
class TaxelBindings:
    regions: tuple[str, ...]
    grid_indices: np.ndarray
    channels: np.ndarray
    uv: np.ndarray
    triangle_indices: np.ndarray
    node_indices: np.ndarray
    barycentric: np.ndarray


def build_open_vest_mesh(
    circumference_cells: int = 32,
    vertical_cells: int = 20,
    *,
    height: float = 0.48,
    bottom_axes: tuple[float, float] = (0.17, 0.21),
    top_axes: tuple[float, float] = (0.19, 0.24),
    z_bottom: float = 0.0,
    seam_angle: float = -math.pi / 2,
    seam_gap: float = math.radians(12.0),
) -> SurfaceMesh:
    """Build a tapered elliptical surface with a real, non-duplicated seam."""
    if circumference_cells < 2 or vertical_cells < 1:
        raise ValueError("mesh needs at least 2 circumference and 1 vertical cells")
    if height <= 0 or any(axis <= 0 for axis in (*bottom_axes, *top_axes)):
        raise ValueError("height and ellipse axes must be positive")
    if not 0 < seam_gap < math.pi:
        raise ValueError("seam_gap must be between 0 and pi radians")

    rows, cols = vertical_cells + 1, circumference_cells + 1
    theta_start = seam_angle + seam_gap / 2
    theta_span = 2 * math.pi - seam_gap
    u = np.linspace(0.0, 1.0, cols, dtype=np.float64)
    v = np.linspace(0.0, 1.0, rows, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    theta = theta_start + theta_span * uu
    axis_x = bottom_axes[0] + (top_axes[0] - bottom_axes[0]) * vv
    axis_y = bottom_axes[1] + (top_axes[1] - bottom_axes[1]) * vv
    positions = np.stack(
        (axis_x * np.cos(theta), axis_y * np.sin(theta), z_bottom + height * vv),
        axis=-1,
    ).reshape(-1, 3)
    uv = np.stack((uu, vv), axis=-1).reshape(-1, 2)

    triangles = np.empty((2 * vertical_cells * circumference_cells, 3), dtype=np.int64)
    cursor = 0
    for row in range(vertical_cells):
        for col in range(circumference_cells):
            lower_left = row * cols + col
            lower_right = lower_left + 1
            upper_left = lower_left + cols
            upper_right = upper_left + 1
            triangles[cursor] = (lower_left, lower_right, upper_right)
            triangles[cursor + 1] = (lower_left, upper_right, upper_left)
            cursor += 2

    top_mask = np.zeros(rows * cols, dtype=bool)
    top_mask[-cols:] = True
    return SurfaceMesh(
        positions=positions,
        triangles=triangles,
        uv=uv,
        top_mask=top_mask,
        grid_shape=(rows, cols),
        theta_start=theta_start,
        theta_span=theta_span,
    )


def _angle_to_u(mesh: SurfaceMesh, angles: np.ndarray) -> np.ndarray:
    angular_offset = np.mod(angles - mesh.theta_start, 2 * math.pi)
    if np.any(angular_offset > mesh.theta_span + 1e-12):
        raise ValueError("taxel region overlaps the open seam")
    return angular_offset / mesh.theta_span


def _logical_region_uv(
    mesh: SurfaceMesh,
    *,
    rows: int,
    cols: int,
    center_angle: float,
    half_span: float,
    v_top: float,
    v_bottom: float,
) -> np.ndarray:
    angles = np.linspace(center_angle - half_span, center_angle + half_span, cols)
    u = _angle_to_u(mesh, angles)
    v = np.linspace(v_top, v_bottom, rows)
    uu, vv = np.meshgrid(u, v)
    return np.stack((uu, vv), axis=-1).reshape(-1, 2)


def _bind_uv(mesh: SurfaceMesh, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if np.any(~np.isfinite(uv)) or np.any((uv < 0.0) | (uv > 1.0)):
        raise ValueError("uv coordinates must be finite and inside [0, 1]")

    rows, cols = mesh.grid_shape
    vertical_cells, circumference_cells = rows - 1, cols - 1
    scaled_u = uv[:, 0] * circumference_cells
    scaled_v = uv[:, 1] * vertical_cells
    cell_col = np.minimum(np.floor(scaled_u).astype(np.int64), circumference_cells - 1)
    cell_row = np.minimum(np.floor(scaled_v).astype(np.int64), vertical_cells - 1)
    local_u = scaled_u - cell_col
    local_v = scaled_v - cell_row

    lower_triangle = local_u >= local_v
    triangle_indices = 2 * (cell_row * circumference_cells + cell_col) + (~lower_triangle)
    barycentric = np.empty((len(uv), 3), dtype=np.float64)
    barycentric[lower_triangle] = np.stack(
        (
            1.0 - local_u[lower_triangle],
            local_u[lower_triangle] - local_v[lower_triangle],
            local_v[lower_triangle],
        ),
        axis=1,
    )
    barycentric[~lower_triangle] = np.stack(
        (
            1.0 - local_v[~lower_triangle],
            local_u[~lower_triangle],
            local_v[~lower_triangle] - local_u[~lower_triangle],
        ),
        axis=1,
    )
    return triangle_indices, mesh.triangles[triangle_indices], barycentric


def build_vest_taxel_bindings(
    mesh: SurfaceMesh, calibration: Calibration = DEFAULT_CALIBRATION
) -> TaxelBindings:
    """Bind the 48 chest and 40 back JuQiao taxels to mesh triangles."""
    layouts = (
        ("front_chest", 6, 8, 0.0, math.radians(58.0), 0.86, 0.46),
        ("back", 5, 8, math.pi, math.radians(54.0), 0.84, 0.50),
    )
    regions: list[str] = []
    grid_indices: list[tuple[int, int]] = []
    channels: list[int] = []
    uv_parts: list[np.ndarray] = []
    for region, rows, cols, center, half_span, v_top, v_bottom in layouts:
        region_channels = flatten(channels_for_region(region, calibration))
        if len(region_channels) != rows * cols:
            raise ValueError(f"{region}: mapping size does not match its logical grid")
        regions.extend([region] * (rows * cols))
        grid_indices.extend((row, col) for row in range(rows) for col in range(cols))
        channels.extend(region_channels)
        uv_parts.append(
            _logical_region_uv(
                mesh,
                rows=rows,
                cols=cols,
                center_angle=center,
                half_span=half_span,
                v_top=v_top,
                v_bottom=v_bottom,
            )
        )

    uv = np.concatenate(uv_parts, axis=0)
    triangle_indices, node_indices, barycentric = _bind_uv(mesh, uv)
    return TaxelBindings(
        regions=tuple(regions),
        grid_indices=np.asarray(grid_indices, dtype=np.int64),
        channels=np.asarray(channels, dtype=np.int64),
        uv=uv,
        triangle_indices=triangle_indices,
        node_indices=node_indices,
        barycentric=barycentric,
    )


def interpolate_overlay_positions_normals(
    deformed_nodes: np.ndarray,
    mesh: SurfaceMesh,
    bindings: TaxelBindings,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate smooth taxel positions and normals from deformed cloth nodes."""
    nodes = np.asarray(deformed_nodes, dtype=np.float64)
    if nodes.shape != mesh.positions.shape or np.any(~np.isfinite(nodes)):
        raise ValueError(f"deformed_nodes must be finite with shape {mesh.positions.shape}")

    triangle_nodes = nodes[mesh.triangles]
    face_vectors = np.cross(
        triangle_nodes[:, 1] - triangle_nodes[:, 0],
        triangle_nodes[:, 2] - triangle_nodes[:, 0],
    )
    if np.any(np.linalg.norm(face_vectors, axis=1) <= 1e-12):
        raise ValueError("deformed mesh contains a degenerate triangle")

    node_normals = np.zeros_like(nodes)
    for corner in range(3):
        np.add.at(node_normals, mesh.triangles[:, corner], face_vectors)
    node_norm = np.linalg.norm(node_normals, axis=1, keepdims=True)
    node_normals /= np.maximum(node_norm, 1e-12)

    weights = bindings.barycentric[..., None]
    positions = np.sum(nodes[bindings.node_indices] * weights, axis=1)
    normals = np.sum(node_normals[bindings.node_indices] * weights, axis=1)
    normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    if np.any(normal_norm <= 1e-12):
        raise ValueError("cannot interpolate a valid taxel normal")
    return positions, normals / normal_norm
