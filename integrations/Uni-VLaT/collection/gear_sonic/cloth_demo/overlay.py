"""Render-only, batched tactile overlay for the deformable torso prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gear_sonic.tactile_3d.heat_style import DEFAULT_HEAT_STYLE, HeatStyle

from .geometry import (
    SurfaceMesh,
    TaxelBindings,
    interpolate_overlay_positions_normals,
)


TORSO_TAXEL_COUNT = 88
GARMENT_TAXEL_COUNT = 624


@dataclass(frozen=True)
class OverlayFrame:
    """Flattened vertex data for one quad per mapped torso taxel."""

    points: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray


def build_quad_vertices(
    centers: np.ndarray,
    normals: np.ndarray,
    *,
    half_extent: tuple[float, float] = (0.010, 0.008),
    surface_offset: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Build consistently wound, unshared quad vertices around surface samples."""
    centers = np.asarray(centers, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1:] != (3,) or normals.shape != centers.shape:
        raise ValueError("centers and normals must have matching shape (N, 3)")
    if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(normals)):
        raise ValueError("centers and normals must be finite")
    half_u, half_v = map(float, half_extent)
    if (
        half_u <= 0
        or half_v <= 0
        or not np.isfinite((half_u, half_v, surface_offset)).all()
    ):
        raise ValueError("quad extents must be positive and surface_offset must be finite")

    normal_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    if np.any(normal_lengths <= 1e-12):
        raise ValueError("normals must be non-zero")
    unit_normals = normals / normal_lengths

    references = np.zeros_like(unit_normals)
    references[:, 2] = 1.0
    references[np.abs(unit_normals[:, 2]) > 0.9] = (0.0, 1.0, 0.0)
    tangents = np.cross(references, unit_normals)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    bitangents = np.cross(unit_normals, tangents)

    center = centers + surface_offset * unit_normals
    corners = np.stack(
        (
            center - half_u * tangents - half_v * bitangents,
            center + half_u * tangents - half_v * bitangents,
            center + half_u * tangents + half_v * bitangents,
            center - half_u * tangents + half_v * bitangents,
        ),
        axis=1,
    )
    return corners.reshape(-1, 3), np.repeat(unit_normals, 4, axis=0)


def build_vertex_heat(
    bindings: TaxelBindings,
    vest_values: np.ndarray,
    *,
    heat_style: HeatStyle = DEFAULT_HEAT_STYLE,
    inactive_color: tuple[float, float, float] = (0.040, 0.025, 0.100),
    inactive_opacity: float = 0.22,
    active_opacity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map one-based vest channels to per-vertex colors on a fixed raw scale."""
    values = np.asarray(vest_values, dtype=np.float64)
    channels = np.asarray(bindings.channels, dtype=np.int64)
    if values.shape != (256,) or np.any(~np.isfinite(values)):
        raise ValueError("vest_values must contain 256 finite raw channel values")
    if channels.shape != (len(bindings.regions),) or np.any((channels < 1) | (channels > 256)):
        raise ValueError("bindings must contain valid one-based vest channels")
    inactive_color_array = np.asarray(inactive_color, dtype=np.float64)
    if inactive_color_array.shape != (3,) or np.any(~np.isfinite(inactive_color_array)):
        raise ValueError("inactive_color must contain three finite components")
    if not 0.0 <= inactive_opacity <= 1.0 or not 0.0 <= active_opacity <= 1.0:
        raise ValueError("opacities must be in [0, 1]")

    mapped_values = values[channels - 1]
    active = np.asarray([heat_style.active(value) for value in mapped_values])
    taxel_colors = np.tile(inactive_color_array, (len(channels), 1))
    if np.any(active):
        taxel_colors[active] = np.asarray(
            [heat_style.color(value) for value in mapped_values[active]], dtype=np.float64
        )
    taxel_opacities = np.where(active, active_opacity, inactive_opacity)
    return np.repeat(taxel_colors, 4, axis=0), np.repeat(taxel_opacities, 4)


def build_overlay_frame(
    deformed_nodes: np.ndarray,
    surface_mesh: SurfaceMesh,
    bindings: TaxelBindings,
    vest_values: np.ndarray,
    *,
    heat_style: HeatStyle = DEFAULT_HEAT_STYLE,
    half_extent: tuple[float, float] = (0.010, 0.008),
    surface_offset: float = 0.002,
    inactive_opacity: float = 0.22,
    active_opacity: float = 1.0,
) -> OverlayFrame:
    """Create all dynamic overlay attributes without importing USD or Isaac Sim."""
    if len(bindings.regions) != TORSO_TAXEL_COUNT:
        raise ValueError(f"torso prototype requires {TORSO_TAXEL_COUNT} taxel bindings")
    centers, taxel_normals = interpolate_overlay_positions_normals(
        deformed_nodes, surface_mesh, bindings
    )
    points, normals = build_quad_vertices(
        centers,
        taxel_normals,
        half_extent=half_extent,
        surface_offset=surface_offset,
    )
    colors, opacities = build_vertex_heat(
        bindings,
        vest_values,
        heat_style=heat_style,
        inactive_opacity=inactive_opacity,
        active_opacity=active_opacity,
    )
    return OverlayFrame(points, normals, colors, opacities)


class TactileOverlay:
    """One non-colliding USD mesh containing all 88 torso heat quads."""

    def __init__(
        self,
        stage: Any,
        surface_mesh: SurfaceMesh,
        bindings: TaxelBindings,
        *,
        path: str = "/World/JuQiaoCloth/TactileOverlay",
        heat_style: HeatStyle = DEFAULT_HEAT_STYLE,
        half_extent: tuple[float, float] = (0.010, 0.008),
        surface_offset: float = 0.002,
        inactive_opacity: float = 0.22,
        active_opacity: float = 1.0,
    ) -> None:
        if len(bindings.regions) != TORSO_TAXEL_COUNT:
            raise ValueError(f"torso prototype requires {TORSO_TAXEL_COUNT} taxel bindings")

        # Keep module import usable in normal Python; USD is required only here.
        from pxr import Sdf, UsdGeom, Vt

        self._surface_mesh = surface_mesh
        self._bindings = bindings
        self._heat_style = heat_style
        self._half_extent = half_extent
        self._surface_offset = surface_offset
        self._inactive_opacity = inactive_opacity
        self._active_opacity = active_opacity
        self._Vt = Vt

        self.mesh = UsdGeom.Mesh.Define(stage, path)
        self.mesh.CreateFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(TORSO_TAXEL_COUNT, 4, dtype=np.int32))
        )
        self.mesh.CreateFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.arange(4 * TORSO_TAXEL_COUNT, dtype=np.int32))
        )
        self.mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreatePointsAttr()
        self.mesh.CreateNormalsAttr()
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        primvars = UsdGeom.PrimvarsAPI(self.mesh)
        self._display_color = primvars.CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
        )
        self._display_opacity = primvars.CreatePrimvar(
            "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        )

        prim = self.mesh.GetPrim()
        prim.CreateAttribute("tactile:renderOnly", Sdf.ValueTypeNames.Bool, custom=True).Set(True)
        prim.CreateAttribute("tactile:visibleTaxelCount", Sdf.ValueTypeNames.Int, custom=True).Set(
            TORSO_TAXEL_COUNT
        )
        prim.CreateAttribute("tactile:garmentTaxelCount", Sdf.ValueTypeNames.Int, custom=True).Set(
            GARMENT_TAXEL_COUNT
        )
        prim.CreateAttribute("tactile:description", Sdf.ValueTypeNames.String, custom=True).Set(
            "JuQiao torso prototype: 88 rendered vest taxels of the 624-taxel garment system"
        )
        prim.CreateAttribute("tactile:channelIndexing", Sdf.ValueTypeNames.String, custom=True).Set(
            "one-based mapping; raw value is vest_values[channel - 1]"
        )
        prim.CreateAttribute("tactile:channels", Sdf.ValueTypeNames.IntArray, custom=True).Set(
            Vt.IntArray.FromNumpy(np.asarray(bindings.channels, dtype=np.int32))
        )

        self.update(surface_mesh.positions, np.zeros(256, dtype=np.float64))

    def update(self, deformed_nodes: np.ndarray, vest_values: np.ndarray) -> None:
        """Write points, normals, colors and opacity once each for the whole mesh."""
        frame = build_overlay_frame(
            deformed_nodes,
            self._surface_mesh,
            self._bindings,
            vest_values,
            heat_style=self._heat_style,
            half_extent=self._half_extent,
            surface_offset=self._surface_offset,
            inactive_opacity=self._inactive_opacity,
            active_opacity=self._active_opacity,
        )
        vec3f = self._Vt.Vec3fArray.FromNumpy
        self.mesh.GetPointsAttr().Set(vec3f(np.ascontiguousarray(frame.points, dtype=np.float32)))
        self.mesh.GetNormalsAttr().Set(vec3f(np.ascontiguousarray(frame.normals, dtype=np.float32)))
        self._display_color.Set(vec3f(np.ascontiguousarray(frame.colors, dtype=np.float32)))
        self._display_opacity.Set(
            self._Vt.FloatArray.FromNumpy(np.ascontiguousarray(frame.opacities, dtype=np.float32))
        )


UsdTactileOverlay = TactileOverlay
