"""Isaac/PhysX authoring helpers for the standalone JuQiao cloth prototype."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import SurfaceMesh


@dataclass(frozen=True)
class ClothPhysicsConfig:
    hz: int = 120
    mass: float = 0.22
    rest_offset: float = 0.004
    contact_offset: float = 0.012
    youngs_modulus: float = 5.0e5
    poissons_ratio: float = 0.30
    thickness: float = 0.006
    bend_stiffness: float = 0.35


@dataclass(frozen=True)
class TorsoHull:
    points: np.ndarray
    triangles: np.ndarray
    z_bottom: float
    z_top: float
    bottom_axes: tuple[float, float]
    top_axes: tuple[float, float]


def build_torso_hull(
    *,
    z_bottom: float = 0.80,
    z_top: float = 1.28,
    bottom_axes: tuple[float, float] = (0.155, 0.195),
    top_axes: tuple[float, float] = (0.175, 0.225),
    segments: int = 32,
) -> TorsoHull:
    """Return a closed tapered elliptical convex proxy for the torso."""
    if z_top <= z_bottom or segments < 8 or any(
        value <= 0 for value in (*bottom_axes, *top_axes)
    ):
        raise ValueError("invalid torso hull dimensions")
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    bottom = np.column_stack(
        (
            bottom_axes[0] * np.cos(angles),
            bottom_axes[1] * np.sin(angles),
            np.full(segments, z_bottom),
        )
    )
    top = np.column_stack(
        (
            top_axes[0] * np.cos(angles),
            top_axes[1] * np.sin(angles),
            np.full(segments, z_top),
        )
    )
    points = np.vstack((bottom, top, (0.0, 0.0, z_bottom), (0.0, 0.0, z_top)))
    bottom_center, top_center = 2 * segments, 2 * segments + 1
    triangles: list[tuple[int, int, int]] = []
    for index in range(segments):
        next_index = (index + 1) % segments
        triangles.extend(
            (
                (index, next_index, segments + next_index),
                (index, segments + next_index, segments + index),
                (bottom_center, next_index, index),
                (top_center, segments + index, segments + next_index),
            )
        )
    return TorsoHull(
        points=np.asarray(points, dtype=np.float64),
        triangles=np.asarray(triangles, dtype=np.int64),
        z_bottom=z_bottom,
        z_top=z_top,
        bottom_axes=bottom_axes,
        top_axes=top_axes,
    )


def torso_node_clearance(nodes: np.ndarray, hull: TorsoHull) -> np.ndarray:
    """Conservative radial node clearance from the tapered torso proxy."""
    nodes = np.asarray(nodes, dtype=np.float64)
    interpolation = np.clip(
        (nodes[:, 2] - hull.z_bottom) / (hull.z_top - hull.z_bottom), 0.0, 1.0
    )
    axis_x = hull.bottom_axes[0] + interpolation * (
        hull.top_axes[0] - hull.bottom_axes[0]
    )
    axis_y = hull.bottom_axes[1] + interpolation * (
        hull.top_axes[1] - hull.bottom_axes[1]
    )
    normalized_radius = np.sqrt((nodes[:, 0] / axis_x) ** 2 + (nodes[:, 1] / axis_y) ** 2)
    return (normalized_radius - 1.0) * np.minimum(axis_x, axis_y)


def point_to_triangle_mesh_distance(
    point: np.ndarray, nodes: np.ndarray, triangles: np.ndarray
) -> float:
    """Return the exact unsigned distance from a point to a triangle mesh."""
    point = np.asarray(point, dtype=np.float64)
    nodes = np.asarray(nodes, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    if point.shape != (3,) or nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError("point/nodes must have shapes (3,) and (N, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError("triangles must have shape (M, 3) with M > 0")

    vertices = nodes[triangles]
    a, b, c = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    ab, ac = b - a, c - a
    ap = point - a
    dot00 = np.einsum("ij,ij->i", ab, ab)
    dot01 = np.einsum("ij,ij->i", ab, ac)
    dot11 = np.einsum("ij,ij->i", ac, ac)
    dot20 = np.einsum("ij,ij->i", ap, ab)
    dot21 = np.einsum("ij,ij->i", ap, ac)
    denominator = dot00 * dot11 - dot01 * dot01
    valid = denominator > np.finfo(np.float64).eps
    inverse = np.zeros_like(denominator)
    inverse[valid] = 1.0 / denominator[valid]
    v = (dot11 * dot20 - dot01 * dot21) * inverse
    w = (dot00 * dot21 - dot01 * dot20) * inverse
    inside = valid & (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)

    closest = np.empty_like(a)
    closest[inside] = (
        a[inside] + v[inside, None] * ab[inside] + w[inside, None] * ac[inside]
    )

    outside = ~inside
    if np.any(outside):
        edge_starts = np.stack((a[outside], b[outside], c[outside]), axis=1)
        edge_ends = np.stack((b[outside], c[outside], a[outside]), axis=1)
        edges = edge_ends - edge_starts
        edge_lengths_squared = np.einsum("ijk,ijk->ij", edges, edges)
        projections = np.einsum(
            "ijk,ijk->ij", point - edge_starts, edges
        ) / np.maximum(edge_lengths_squared, np.finfo(np.float64).eps)
        projections = np.clip(projections, 0.0, 1.0)
        candidates = edge_starts + projections[:, :, None] * edges
        squared_distances = np.einsum(
            "ijk,ijk->ij", candidates - point, candidates - point
        )
        closest[outside] = candidates[
            np.arange(len(candidates)), np.argmin(squared_distances, axis=1)
        ]
    return float(np.linalg.norm(closest - point, axis=1).min())


def _author_mesh(stage, path: str, points: np.ndarray, triangles: np.ndarray):
    from pxr import Gf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, point)) for point in points]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(triangles)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(triangles.reshape(-1).tolist()))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def author_cloth_physics(
    stage,
    mesh_data: SurfaceMesh,
    config: ClothPhysicsConfig,
    *,
    cloth_path: str = "/World/JuQiaoVest",
    anchor_path: str = "/World/JuQiaoVestAnchor",
) -> str:
    """Author a direct surface mesh, material, and explicit fixed-edge attachment."""
    from omni.physx.scripts import deformableUtils, physicsUtils
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    cloth = _author_mesh(stage, cloth_path, mesh_data.positions, mesh_data.triangles)
    cloth.CreateDisplayColorAttr().Set([Gf.Vec3f(0.035, 0.045, 0.070)])
    st = UsdGeom.PrimvarsAPI(cloth).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, uv)) for uv in mesh_data.uv]))
    if not deformableUtils.set_physics_surface_deformable_body(stage, Sdf.Path(cloth_path)):
        raise RuntimeError("Failed to create direct surface-deformable vest")

    prim = cloth.GetPrim()
    prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
    prim.GetAttribute("omniphysics:mass").Set(config.mass)
    prim.GetAttribute("physxDeformableBody:selfCollision").Set(True)
    prim.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
    prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(16)
    prim.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Set(4)
    prim.GetAttribute("physxDeformableBody:collisionIterationMultiplier").Set(4)
    prim.GetAttribute("physxDeformableBody:maxLinearVelocity").Set(
        config.contact_offset * config.hz
    )
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collision.GetRestOffsetAttr().Set(config.rest_offset)
    collision.GetContactOffsetAttr().Set(config.contact_offset)

    material_path = Sdf.Path("/World/JuQiaoVestPhysicsMaterial")
    if not deformableUtils.add_surface_deformable_material(
        stage,
        material_path,
        density=450.0,
        dynamic_friction=0.45,
        youngs_modulus=config.youngs_modulus,
        poissons_ratio=config.poissons_ratio,
        surface_thickness=config.thickness,
        surface_bend_stiffness=config.bend_stiffness,
    ):
        raise RuntimeError("Failed to create vest deformable material")
    physicsUtils.add_physics_material_to_prim(stage, prim, material_path)
    material_prim = stage.GetPrimAtPath(material_path)
    material_prim.ApplyAPI("PhysxSurfaceDeformableMaterialAPI")
    material_prim.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(0.025)
    material_prim.GetAttribute("physxDeformableMaterial:bendDamping").Set(0.025)

    anchor = UsdGeom.Xform.Define(stage, anchor_path)
    anchor_body = UsdPhysics.RigidBodyAPI.Apply(anchor.GetPrim())
    anchor_body.CreateRigidBodyEnabledAttr(True)
    anchor_body.CreateKinematicEnabledAttr(True)
    top_indices = np.flatnonzero(mesh_data.top_mask)
    attachment = stage.DefinePrim(
        f"{anchor_path}/FixedTopRing", "OmniPhysicsVtxXformAttachment"
    )
    attachment.GetAttribute("omniphysics:attachmentEnabled").Set(True)
    attachment.GetRelationship("omniphysics:src0").SetTargets([Sdf.Path(cloth_path)])
    attachment.GetRelationship("omniphysics:src1").SetTargets([Sdf.Path(anchor_path)])
    attachment.GetAttribute("omniphysics:vtxIndicesSrc0").Set(Vt.IntArray(top_indices.tolist()))
    attachment.GetAttribute("omniphysics:localPositionsSrc1").Set(
        Vt.Vec3fArray(
            [Gf.Vec3f(*map(float, mesh_data.positions[index])) for index in top_indices]
        )
    )

    visual_material = UsdShade.Material.Define(stage, "/World/Looks/JuQiaoVest")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/JuQiaoVest/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.025, 0.035, 0.060)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
    visual_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(prim).Bind(visual_material)
    return cloth_path


def author_torso_collider(stage, hull: TorsoHull, *, path: str = "/World/TorsoProxy") -> str:
    """Author the static tapered convex collision proxy beneath the vest."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    mesh = _author_mesh(stage, path, hull.points, hull.triangles)
    mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(0.18, 0.21, 0.27)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set(
        UsdPhysics.Tokens.convexHull
    )
    mesh.GetPrim().CreateAttribute("prototype:role", Sdf.ValueTypeNames.String).Set(
        "static tapered torso collision proxy"
    )
    return path


def author_kinematic_pad(
    stage,
    *,
    path: str = "/World/SyntheticContactPad",
    radius: float = 0.06,
    position: tuple[float, float, float] = (0.36, 0.0, 1.08),
):
    """Create a visible kinematic sphere and return its prim path."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    pad = UsdGeom.Sphere.Define(stage, path)
    pad.CreateRadiusAttr(radius)
    translate = UsdGeom.Xformable(pad.GetPrim()).AddTranslateOp()
    translate.Set(Gf.Vec3d(*position))
    collision = UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    collision.CreateCollisionEnabledAttr(True)
    rigid = UsdPhysics.RigidBodyAPI.Apply(pad.GetPrim())
    rigid.CreateKinematicEnabledAttr(True)
    pad.GetPrim().CreateAttribute("prototype:signal", Sdf.ValueTypeNames.String).Set(
        "synthetic geometric proximity, not measured force"
    )
    material = UsdShade.Material.Define(stage, "/World/Looks/SyntheticPad")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/SyntheticPad/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.95, 0.32, 0.04)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.24)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.38)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(pad.GetPrim()).Bind(material)
    return path
