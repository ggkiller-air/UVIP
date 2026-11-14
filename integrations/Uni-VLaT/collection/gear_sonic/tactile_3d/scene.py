"""Procedural garment and exact per-taxel heat overlay for Isaac Sim."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from .heat_style import DEFAULT_HEAT_STYLE, HeatStyle, heat_color
from .mapping import Calibration, VEST_REGIONS, channels_for_region, sleeve_channel_grid


ROBOT_ROOT = "/World/G1"


@dataclass
class Taxel:
    device: str
    channel: int
    prim_path: str
    material: UsdShade.Shader
    imageable: UsdGeom.Imageable
    last_value: int | None = None
    last_vmax: float | None = None
    last_active: bool | None = None


def _material(stage: Usd.Stage, name: str, color: tuple[float, float, float], *, roughness: float, emissive: float = 0.0) -> tuple[UsdShade.Material, UsdShade.Shader]:
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(component * emissive for component in color))
    )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, shader


def _fabric_material(stage: Usd.Stage, name: str, tint: tuple[float, float, float]) -> UsdShade.Material:
    """Create a tiled PBR cloth material from the bundled CC0 Fabric030 maps."""
    material_dir = Path(__file__).resolve().parent / "assets" / "Fabric030_1K-JPG"
    color_path = material_dir / "Fabric030_1K-JPG_Color.jpg"
    roughness_path = material_dir / "Fabric030_1K-JPG_Roughness.jpg"
    normal_path = material_dir / "Fabric030_1K-JPG_NormalGL.jpg"
    if not all(path.exists() for path in (color_path, roughness_path, normal_path)):
        return _material(stage, name, tint, roughness=0.9)[0]

    base = f"/World/Looks/{name}"
    material = UsdShade.Material.Define(stage, base)
    surface = UsdShade.Shader.Define(stage, f"{base}/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.46)
    surface.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.0)

    reader = UsdShade.Shader.Define(stage, f"{base}/TexCoord")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    diffuse = UsdShade.Shader.Define(stage, f"{base}/DiffuseTexture")
    diffuse.CreateIdAttr("UsdUVTexture")
    diffuse.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(color_path.as_posix()))
    diffuse.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    diffuse.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    diffuse.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    diffuse.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    diffuse.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(0.028, 0.030, 0.034, 0.0)
    )
    diffuse.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    diffuse.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diffuse.ConnectableAPI(), "rgb")

    roughness = UsdShade.Shader.Define(stage, f"{base}/RoughnessTexture")
    roughness.CreateIdAttr("UsdUVTexture")
    roughness.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(roughness_path.as_posix()))
    roughness.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    roughness.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    roughness.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    # Keep a genuinely matte textile response while retaining enough local
    # variation for grazing lights to reveal the weave.
    roughness.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(0.55, 0.55, 0.55, 1.0)
    )
    roughness.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(0.38, 0.38, 0.38, 0.0)
    )
    roughness.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    roughness.CreateOutput("r", Sdf.ValueTypeNames.Float)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(roughness.ConnectableAPI(), "r")

    normal = UsdShade.Shader.Define(stage, f"{base}/NormalTexture")
    normal.CreateIdAttr("UsdUVTexture")
    normal.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(normal_path.as_posix()))
    normal.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    normal.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    normal.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    # Slightly reinforce the tangent-space weave.  Geometry still carries the
    # garment silhouette; this only restores micro-relief lost on downsampling.
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(0.50, 0.50, 2.0, 1.0)
    )
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(-0.25, -0.25, -1.0, 0.0)
    )
    normal.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.ConnectableAPI(), "rgb")

    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material


def _cube(stage: Usd.Stage, path: str, center: tuple[float, float, float], half_scale: tuple[float, float, float], material: UsdShade.Material, rotate_z_deg: float = 0.0, rotate_x_deg: float = 0.0) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rotate_x_deg:
        xf.AddRotateXOp().Set(float(rotate_x_deg))
    if rotate_z_deg:
        xf.AddRotateZOp().Set(float(rotate_z_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(*half_scale))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)
    return cube


def _smooth_normals(
    points: list[tuple[float, float, float]], faces: list[tuple[int, ...]]
) -> list[Gf.Vec3f]:
    vertices = np.asarray(points, dtype=np.float64)
    normals = np.zeros_like(vertices)
    for face in faces:
        for corner in range(1, len(face) - 1):
            triangle = (face[0], face[corner], face[corner + 1])
            normal = np.cross(
                vertices[triangle[1]] - vertices[triangle[0]],
                vertices[triangle[2]] - vertices[triangle[0]],
            )
            for index in triangle:
                normals[index] += normal
    lengths = np.linalg.norm(normals, axis=1)
    normals[lengths > 1e-12] /= lengths[lengths > 1e-12, None]
    normals[lengths <= 1e-12] = (0.0, 0.0, 1.0)
    return [Gf.Vec3f(*map(float, normal)) for normal in normals]


def _mesh(
    stage: Usd.Stage,
    path: str,
    points: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
    material: UsdShade.Material,
    *,
    st: list[tuple[float, float]] | None = None,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(_smooth_normals(points, faces))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if st is None:
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        y_span = max(max(ys) - min(ys), 1e-6)
        z_span = max(max(zs) - min(zs), 1e-6)
        st = [
            ((point[1] - min(ys)) / y_span, (point[2] - min(zs)) / z_span)
            for point in points
        ]
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set([Gf.Vec2f(*uv) for uv in st])
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return mesh


def _weld_ring_seam_normals(
    mesh: UsdGeom.Mesh, ring_count: int, segments: int
) -> None:
    """Make duplicated UV seam vertices share one smooth geometric normal."""
    normals = list(mesh.GetNormalsAttr().Get())
    stride = segments + 1
    for ring_index in range(ring_count):
        first = ring_index * stride
        last = first + segments
        average = np.asarray(normals[first], dtype=np.float64) + np.asarray(
            normals[last], dtype=np.float64
        )
        length = float(np.linalg.norm(average))
        if length <= 1e-12:
            continue
        welded = Gf.Vec3f(*map(float, average / length))
        normals[first] = welded
        normals[last] = welded
    mesh.GetNormalsAttr().Set(normals)


def _tile(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    half_scale: tuple[float, float, float],
    material: UsdShade.Material,
    rotate_z_deg: float = 0.0,
    rotate_x_deg: float = 0.0,
) -> UsdGeom.Mesh:
    """Create a round surface decal instead of an armour-like thick cube."""
    thin_axis = int(np.argmin(np.asarray(half_scale)))
    plane_axes = [axis for axis in range(3) if axis != thin_axis]
    points: list[tuple[float, float, float]] = []
    segments = 12
    for segment in range(segments):
        angle = 2.0 * math.pi * segment / segments
        point = [0.0, 0.0, 0.0]
        point[plane_axes[0]] = math.cos(angle) * half_scale[plane_axes[0]]
        point[plane_axes[1]] = math.sin(angle) * half_scale[plane_axes[1]]
        points.append(tuple(point))
    face = tuple(reversed(range(segments))) if thin_axis == 1 else tuple(range(segments))
    tile = _mesh(
        stage,
        path,
        points,
        [face],
        material,
        st=[
            (0.5 + 0.5 * math.cos(2.0 * math.pi * index / segments),
             0.5 + 0.5 * math.sin(2.0 * math.pi * index / segments))
            for index in range(segments)
        ],
    )
    xf = UsdGeom.Xformable(tile.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rotate_x_deg:
        xf.AddRotateXOp().Set(float(rotate_x_deg))
    if rotate_z_deg:
        xf.AddRotateZOp().Set(float(rotate_z_deg))
    return tile


def _cylinder_shell(
    stage: Usd.Stage,
    path: str,
    *,
    axis: str,
    radius: float,
    height: float,
    center: Gf.Vec3d,
    material: UsdShade.Material,
    segments: int = 32,
    axial_segments: int = 8,
    taper: float = 0.0,
    wrinkle: float = 0.0,
    u_repeats: float = 1.0,
    v_repeats: float = 0.25,
    close_positive_end: bool = False,
    cinches: tuple[tuple[float, float], ...] = (),
    fullness: tuple[tuple[float, float, float], ...] = (),
    fold_phase: float = 0.0,
    end_wave: float = 0.0,
) -> UsdGeom.Mesh:
    """Author a tapered multi-ring sleeve with explicit seam UVs."""
    points: list[tuple[float, float, float]] = []
    st: list[tuple[float, float]] = []
    for along in range(axial_segments + 1):
        fraction = along / axial_segments
        axial = -0.5 * height + fraction * height
        for segment in range(segments + 1):
            angle = 2.0 * math.pi * segment / segments
            point_axial = axial
            if along == axial_segments and end_wave:
                point_axial += end_wave * (
                    0.72 * math.sin(2.0 * angle + fold_phase)
                    + 0.28 * math.sin(5.0 * angle - 0.4)
                )
            local_radius = _gathered_radius(
                radius,
                taper,
                wrinkle,
                fraction,
                angle,
                cinches,
                fullness,
                fold_phase,
            )
            radial_a = local_radius * math.cos(angle)
            radial_b = local_radius * math.sin(angle)
            if axis == "Z":
                points.append((radial_a, radial_b, point_axial))
            elif axis == "X":
                points.append((point_axial, radial_a, radial_b))
            else:
                raise ValueError(f"unsupported cylinder axis: {axis}")
            st.append((u_repeats * segment / segments, v_repeats * fraction))
    stride = segments + 1
    faces = []
    for along in range(axial_segments):
        lower = along * stride
        upper = (along + 1) * stride
        faces.extend(
            (lower + segment, lower + segment + 1,
             upper + segment + 1, upper + segment)
            for segment in range(segments)
        )
    if close_positive_end:
        top = axial_segments * stride
        faces.append(tuple(top + segment for segment in reversed(range(segments))))
    shell = _mesh(stage, path, points, faces, material, st=st)
    _weld_ring_seam_normals(shell, axial_segments + 1, segments)
    UsdGeom.Xformable(shell.GetPrim()).AddTranslateOp().Set(center)
    return shell


def _wrapped_angle_delta(angle: float, centre: float) -> float:
    return math.atan2(math.sin(angle - centre), math.cos(angle - centre))


def _gathered_radius(
    radius: float,
    taper: float,
    wrinkle: float,
    fraction: float,
    angle: float,
    cinches: tuple[tuple[float, float], ...] = (),
    fullness: tuple[tuple[float, float, float], ...] = (),
    fold_phase: float = 0.0,
) -> float:
    """Loose sleeve radius with circumferential folds and strap gathers."""
    envelopes = [
        math.exp(-0.5 * ((fraction - centre) / 0.040) ** 2)
        for centre, _ in cinches
    ]
    fold_suppression = max(
        (
            math.exp(-0.5 * ((fraction - centre) / 0.064) ** 2)
            for centre, _ in cinches
        ),
        default=0.0,
    )
    effective_wrinkle = wrinkle * (1.0 - 0.88 * fold_suppression)
    value = (
        radius
        + taper * (0.5 - fraction)
        + 0.72
        * effective_wrinkle
        * math.sin(math.pi * fraction)
        * math.sin(3.0 * angle + 0.55 + 0.8 * fraction)
    )
    for centre, amplitude, width in fullness:
        value += amplitude * math.exp(
            -0.5 * ((fraction - centre) / width) ** 2
        )
    # Narrow, drifting fold valleys beside each elastic band create the dark
    # creases visible in the physical garment.  They vanish at the band centre
    # so the strap itself remains continuous rather than becoming wavy.
    adjacent_fold = 0.0
    for centre, _ in cinches:
        distance = abs(fraction - centre)
        scaled = distance / 0.070
        adjacent_fold = max(
            adjacent_fold,
            scaled * math.exp(0.5 - 0.5 * scaled * scaled),
        )
    for fold_index, base_angle in enumerate((0.35, 1.95, 3.70, 5.20)):
        centre = base_angle + fold_phase + 0.65 * (fraction - 0.5)
        delta = _wrapped_angle_delta(angle, centre)
        depth = 0.0032 if fold_index % 2 == 0 else 0.0025
        value -= depth * adjacent_fold * math.exp(-0.5 * (delta / 0.21) ** 2)
    for envelope, (_, depth) in zip(envelopes, cinches, strict=True):
        value -= depth * envelope
    return value


def _sleeve_band_shell(
    stage: Usd.Stage,
    path: str,
    *,
    axis: str,
    axial_center: float,
    body_center: float,
    body_height: float,
    radius: float,
    taper: float,
    wrinkle: float,
    cinches: tuple[tuple[float, float], ...],
    fullness: tuple[tuple[float, float, float], ...],
    fold_phase: float,
    height: float,
    material: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Conformal elastic band sampled from the compressed sleeve surface."""
    segments, axial_segments = 40, 12
    points: list[tuple[float, float, float]] = []
    st: list[tuple[float, float]] = []
    for along in range(axial_segments + 1):
        local_axial = -0.5 * height + height * along / axial_segments
        global_axial = axial_center + local_axial
        fraction = min(
            max(
                (global_axial - (body_center - 0.5 * body_height)) / body_height,
                0.0,
            ),
            1.0,
        )
        for segment in range(segments + 1):
            u = segment / segments
            angle = 2.0 * math.pi * u
            smooth_radius = _gathered_radius(
                radius,
                taper,
                0.25 * wrinkle,
                fraction,
                angle,
                cinches,
                fullness,
                fold_phase,
            )
            cloth_radius = _gathered_radius(
                radius,
                taper,
                wrinkle,
                fraction,
                angle,
                cinches,
                fullness,
                fold_phase,
            )
            # The webbing must remain outside every angular cloth fold.  Using
            # only the smoothed profile let high folds poke through and broke
            # the band into faint fragments in the rendered front view.
            local_radius = max(
                smooth_radius + 0.0026,
                cloth_radius + 0.0026,
            )
            local_radius += 0.00045 * math.cos(
                6.0 * math.pi * along / axial_segments
            )
            radial_a = local_radius * math.cos(angle)
            radial_b = local_radius * math.sin(angle)
            if axis == "Z":
                points.append((radial_a, radial_b, local_axial))
            elif axis == "X":
                points.append((local_axial, radial_a, radial_b))
            else:
                raise ValueError(f"unsupported cylinder axis: {axis}")
            st.append((3.0 * u, 0.18 * along / axial_segments))
    stride = segments + 1
    faces = []
    for along in range(axial_segments):
        for segment in range(segments):
            a = along * stride + segment
            faces.append((a, a + 1, a + stride + 1, a + stride))
    band = _mesh(stage, path, points, faces, material, st=st)
    _weld_ring_seam_normals(band, axial_segments + 1, segments)
    translation = (
        Gf.Vec3d(0.0, 0.0, axial_center)
        if axis == "Z"
        else Gf.Vec3d(axial_center, 0.0, 0.0)
    )
    UsdGeom.Xformable(band.GetPrim()).AddTranslateOp().Set(translation)
    return band


def _puffed_shoulder_shell(
    stage: Usd.Stage,
    path: str,
    material: UsdShade.Material,
    phase: float = 0.0,
) -> UsdGeom.Mesh:
    """Open, asymmetric sleeve head matching the gathered physical garment."""
    segments = 40
    rings = (
        (0.083, 0.029),
        (0.073, 0.041),
        (0.055, 0.052),
        (0.030, 0.061),
        (0.000, 0.066),
        (-0.030, 0.064),
        (-0.052, 0.057),
        (-0.072, 0.051),
    )
    points: list[tuple[float, float, float]] = []
    st: list[tuple[float, float]] = []
    for ring_index, (z, radius) in enumerate(rings):
        v = ring_index / (len(rings) - 1)
        for segment in range(segments + 1):
            u = segment / segments
            theta = 2.0 * math.pi * u
            local_radius = (
                radius
                + 0.0042 * math.sin(3.0 * theta + phase + 0.7 * v)
                + 0.0015 * math.sin(5.0 * theta - 0.5 * phase + 1.1 * v)
            )
            fold_envelope = math.sin(math.pi * v) ** 0.7
            for fold_index, fold_angle in enumerate((0.35, 1.85, 3.55, 5.15)):
                delta = _wrapped_angle_delta(
                    theta,
                    fold_angle
                    + phase
                    + (0.22 if fold_index % 2 else -0.18) * v,
                )
                local_radius -= (
                    (0.0042 if fold_index % 2 else 0.0034)
                    * fold_envelope
                    * math.exp(-0.5 * (delta / 0.18) ** 2)
                )
            points.append(
                (
                    0.90 * local_radius * math.cos(theta),
                    local_radius * math.sin(theta),
                    z,
                )
            )
            st.append((3.0 * u, 1.4 * v))
    stride = segments + 1
    faces = []
    faces.append(tuple(reversed(range(segments))))
    for ring_index in range(len(rings) - 1):
        for segment in range(segments):
            a = ring_index * stride + segment
            faces.append((a, a + 1, a + stride + 1, a + stride))
    shell = _mesh(stage, path, points, faces, material, st=st)
    _weld_ring_seam_normals(shell, len(rings), segments)
    return shell


def _elbow_bellows_shell(
    stage: Usd.Stage,
    path: str,
    material: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Open fabric bridge across the elbow; never a closed rigid-looking ball."""
    segments = 40
    rings = (
        (-0.075, 0.047),
        (-0.045, 0.050),
        (-0.015, 0.052),
        (0.020, 0.052),
        (0.050, 0.050),
        (0.070, 0.047),
    )
    points: list[tuple[float, float, float]] = []
    st: list[tuple[float, float]] = []
    for ring_index, (x, radius) in enumerate(rings):
        v = ring_index / (len(rings) - 1)
        for segment in range(segments + 1):
            u = segment / segments
            theta = 2.0 * math.pi * u
            local_radius = radius + 0.0035 * math.sin(3.0 * math.pi * v + 0.8 * math.sin(theta))
            points.append((x, local_radius * math.cos(theta), local_radius * math.sin(theta)))
            st.append((3.0 * u, 0.8 * v))
    stride = segments + 1
    faces = []
    for ring_index in range(len(rings) - 1):
        for segment in range(segments):
            a = ring_index * stride + segment
            faces.append((a, a + 1, a + stride + 1, a + stride))
    shell = _mesh(stage, path, points, faces, material, st=st)
    _weld_ring_seam_normals(shell, len(rings), segments)
    return shell


def _binary_stl_mesh(
    stage: Usd.Stage,
    path: str,
    stl_path: Path,
    material: UsdShade.Material,
    *,
    translate: tuple[float, float, float] | None = None,
) -> UsdGeom.Mesh | None:
    """Load a binary STL already shipped with the repository into the USD stage."""
    if not stl_path.exists():
        return None
    with stl_path.open("rb") as handle:
        handle.seek(80)
        triangle_count = int.from_bytes(handle.read(4), "little")
        dtype = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attribute", "<u2"),
            ]
        )
        triangles = np.fromfile(handle, dtype=dtype, count=triangle_count)
    if len(triangles) != triangle_count:
        raise ValueError(f"truncated STL: {stl_path}")
    vertices = triangles["vertices"].reshape(-1, 3)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * triangle_count)
    mesh.CreateFaceVertexIndicesAttr(list(range(triangle_count * 3)))
    mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, normal)) for normal in triangles["normal"]])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if translate is not None:
        UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*translate))
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    return mesh


def _tag(prim: Usd.Prim, *, device: str, channel: int, row: int, col: int, source: str) -> None:
    prim.CreateAttribute("tactile:device", Sdf.ValueTypeNames.String).Set(device)
    prim.CreateAttribute("tactile:channel", Sdf.ValueTypeNames.Int).Set(channel)
    prim.CreateAttribute("tactile:gridRow", Sdf.ValueTypeNames.Int).Set(row)
    prim.CreateAttribute("tactile:gridCol", Sdf.ValueTypeNames.Int).Set(col)
    prim.CreateAttribute("tactile:mappingSource", Sdf.ValueTypeNames.String).Set(source)


class TactileGarment:
    """Black cloth shell plus individually auditable, animated heat taxels."""

    def __init__(
        self,
        stage: Usd.Stage,
        calibration: Calibration,
        heat_style: HeatStyle = DEFAULT_HEAT_STYLE,
    ):
        self.stage = stage
        self.calibration = calibration
        self.heat_style = heat_style
        self.taxels: list[Taxel] = []
        UsdGeom.Xform.Define(stage, "/World/Looks")
        # Keep the proxy charcoal rather than near-black: at full-body scale a
        # darker multiplier crushes both the woven albedo and grazing-light
        # response into a featureless silhouette.
        self._cloth = _fabric_material(stage, "TorsoCloth", (0.48, 0.50, 0.54))
        self._sleeve_cloth = _fabric_material(
            stage, "SleeveCloth", (0.42, 0.44, 0.48)
        )
        self._sensor_cloth = _fabric_material(
            stage, "SensorCloth", (0.50, 0.52, 0.56)
        )
        self._strap = _material(
            stage, "Strap", (0.17, 0.18, 0.20), roughness=0.88
        )[0]
        self._camera_white, _ = _material(stage, "CameraWhite", (0.86, 0.88, 0.90), roughness=0.38)
        self._chest_shell, _ = _material(
            stage, "ChestShell", (0.48, 0.51, 0.55), roughness=0.56
        )
        self._lens, _ = _material(stage, "CameraLens", (0.002, 0.004, 0.006), roughness=0.16)
        self._cyan, _ = _material(stage, "HeadCyan", (0.0, 0.55, 0.95), roughness=0.26, emissive=3.0)
        self._build_torso()
        self._build_vest_arms()
        self._shade_covered_shoulder_hardware()
        self._build_sleeve("left")
        self._build_sleeve("right")
        self._build_sensor_head()

    def _shade_covered_shoulder_hardware(self) -> None:
        """Hide rigid arm visuals that are fully covered in the photos."""
        for side in ("left", "right"):
            for link_name in (
                "shoulder_pitch_link",
                "shoulder_roll_link",
                "shoulder_yaw_link",
                "elbow_link",
            ):
                prim = self.stage.GetPrimAtPath(
                    f"{ROBOT_ROOT}/{side}_{link_name}/visuals"
                )
                if prim:
                    UsdGeom.Imageable(prim).MakeInvisible()

    def _new_taxel(self, parent: str, device: str, channel: int, row: int, col: int, center: tuple[float, float, float], half_scale: tuple[float, float, float], rotate_z_deg: float = 0.0, rotate_x_deg: float = 0.0, source: str = "repository mapping") -> None:
        name = f"{device}_{channel:03d}"
        material, shader = _material(
            self.stage,
            f"Heat_{name}",
            heat_color(0, 255),
            roughness=0.78,
        )
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
        path = f"{parent}/{name}"
        tile = _tile(
            self.stage,
            path,
            center,
            half_scale,
            material,
            rotate_z_deg,
            rotate_x_deg,
        )
        _tag(tile.GetPrim(), device=device, channel=channel, row=row, col=col, source=source)
        self.taxels.append(Taxel(device, channel, path, shader, UsdGeom.Imageable(tile.GetPrim())))

    def _build_torso(self) -> None:
        parent = f"{ROBOT_ROOT}/torso_link/TactileGarment"
        garment_root = UsdGeom.Xform.Define(self.stage, parent).GetPrim()
        garment_root.CreateAttribute(
            "garment:motionModel", Sdf.ValueTypeNames.String
        ).Set("rigid-link-kinematic")
        garment_root.CreateAttribute(
            "garment:clothSimulation", Sdf.ValueTypeNames.Bool
        ).Set(False)
        garment_root.CreateAttribute(
            "garment:staticWrinkles", Sdf.ValueTypeNames.Bool
        ).Set(True)
        # This is a static, kinematic display proxy.  Separate front/back
        # pattern pieces create real neck and arm openings; deterministic
        # millimetre-scale rest wrinkles provide drape without inventing motion.
        z0, z_top = 0.020, 0.342
        profile_controls = (
            # Close-fitting pattern envelope in torso-link coordinates.  The
            # taxel field still fits inside it, but the upper body no longer
            # forms the broad, flat v5 shield silhouette.
            (0.020, 0.078, 0.112),
            (0.060, 0.082, 0.120),
            (0.100, 0.086, 0.128),
            (0.140, 0.090, 0.136),
            (0.180, 0.093, 0.143),
            (0.220, 0.095, 0.145),
            (0.260, 0.096, 0.150),
            (0.290, 0.094, 0.155),
            (0.310, 0.091, 0.158),
            (0.328, 0.086, 0.160),
            (0.342, 0.080, 0.160),
        )

        def radii_at(z: float) -> tuple[float, float]:
            lower, upper = profile_controls[0], profile_controls[-1]
            for index in range(len(profile_controls) - 1):
                a, b = profile_controls[index], profile_controls[index + 1]
                if a[0] <= z <= b[0]:
                    lower, upper = a, b
                    break
            blend = min(
                max((z - lower[0]) / max(upper[0] - lower[0], 1e-6), 0.0),
                1.0,
            )
            return (
                lower[1] * (1.0 - blend) + upper[1] * blend,
                lower[2] * (1.0 - blend) + upper[2] * blend,
            )

        def wrinkle(z: float, angle: float) -> float:
            height = min(max((z - z0) / (z_top - z0), 0.0), 1.0)
            lower_drape = (1.0 - height) ** 2.0
            body_relief = math.sin(math.pi * height) ** 2
            value = (
                0.0070 * lower_drape * math.sin(4.0 * angle + 0.55)
                + 0.0035 * lower_drape * math.sin(7.0 * angle - 0.9)
                + 0.0045 * body_relief * math.sin(2.0 * angle - 0.8)
                + 0.0020
                * body_relief
                * abs(math.sin(angle)) ** 4
                * math.sin(8.0 * math.pi * height + 0.8 * angle)
                + 0.0035
                * body_relief
                * abs(math.cos(angle)) ** 4
                * math.sin(2.0 * math.pi * height + 3.0 * angle + 0.2)
            )
            for centre, depth, phase in (
                (-0.52, 0.0025, 0.2),
                (0.46, 0.0022, 1.1),
                (math.pi - 0.44, 0.0018, -0.4),
                (-math.pi + 0.50, 0.0020, 0.7),
            ):
                drifting_centre = centre + 0.08 * math.sin(
                    2.0 * math.pi * height + phase
                )
                delta = _wrapped_angle_delta(angle, drifting_centre)
                value -= (
                    depth
                    * body_relief
                    * math.exp(-0.5 * (delta / 0.11) ** 2)
                )
            return value

        def hem_wave(z: float, angle: float) -> float:
            """Fixed 4--6 mm peak-to-peak hem variation, fading upward."""
            fade = min(max(1.0 - (z - z0) / 0.040, 0.0), 1.0) ** 2
            wave = (
                0.0019 * math.sin(3.0 * angle + 0.35)
                + 0.0007 * math.sin(5.0 * angle - 0.6)
            )
            front_weight = max(math.cos(angle), 0.0) ** 3
            back_weight = max(-math.cos(angle), 0.0) ** 3
            # The photographed front is only mildly scalloped; the rear has a
            # visibly longer, asymmetric loose flap below the sensor panel.
            centre_drop = -0.009 * front_weight - 0.020 * back_weight
            centre_drop -= 0.004 * back_weight * (
                0.5 + 0.5 * math.sin(angle + 0.8)
            )
            return fade * (wave + centre_drop)

        def panel_sample(
            side_sign: float,
            z: float,
            y: float,
            *,
            surface_offset: float = 0.0,
        ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            radius_x, radius_y = radii_at(z)
            normalized_y = min(max(y / radius_y, -1.0), 1.0)
            magnitude = abs(normalized_y)
            ellipse_x = radius_x * math.sqrt(max(1.0 - normalized_y**2, 0.0))
            flat_x = radius_x - 0.004 * normalized_y**2
            blend = min(max((magnitude - 0.70) / 0.27, 0.0), 1.0)
            blend = blend * blend * (3.0 - 2.0 * blend)
            base_x = flat_x * (1.0 - blend) + ellipse_x * blend
            base_angle = math.asin(normalized_y)
            angle = base_angle if side_sign > 0.0 else math.pi - base_angle

            def surface_x_at(sample_y: float) -> float:
                sample_n = min(max(sample_y / radius_y, -1.0), 1.0)
                sample_magnitude = abs(sample_n)
                sample_ellipse = radius_x * math.sqrt(
                    max(1.0 - sample_n**2, 0.0)
                )
                sample_flat = radius_x - 0.004 * sample_n**2
                sample_blend = min(
                    max((sample_magnitude - 0.70) / 0.27, 0.0), 1.0
                )
                sample_blend = sample_blend * sample_blend * (
                    3.0 - 2.0 * sample_blend
                )
                return side_sign * (
                    sample_flat * (1.0 - sample_blend)
                    + sample_ellipse * sample_blend
                )

            epsilon = 1e-4
            dx_dy = (
                surface_x_at(y + epsilon) - surface_x_at(y - epsilon)
            ) / (2.0 * epsilon)
            normal_x = side_sign
            normal_y = -side_sign * dx_dy
            normal_length = math.hypot(normal_x, normal_y)
            normal = (
                normal_x / normal_length,
                normal_y / normal_length,
                0.0,
            )
            relief = wrinkle(z, angle) + surface_offset
            point = (
                side_sign * base_x + relief * normal[0],
                y + relief * normal[1],
                z + hem_wave(z, angle),
            )
            return point, normal

        armhole_base = 0.214
        front_neck_low = 0.290
        front_neck_width = 0.102
        back_neck_width = 0.076
        shoulder_outer_width = 0.138

        def outer_width(z: float) -> float:
            _, radius_y = radii_at(z)
            if z <= armhole_base:
                return 0.970 * radius_y
            blend = (z - armhole_base) / (z_top - armhole_base)
            # Delay most of the narrowing until the upper armhole.  This
            # preserves the 8-column chest field while giving the garment a
            # visibly cut-in arm opening and a substantially narrower strap.
            eased = blend * blend
            return (
                (1.0 - eased) * 0.970 * radius_y
                + eased * shoulder_outer_width
            )

        def shoulder_top(
            y_abs: float, neck_low: float, neck_width: float
        ) -> float:
            if y_abs <= neck_width:
                fraction = y_abs / neck_width
                # A half ellipse has the broad rounded bottom of the sewn
                # scoop neck.  The old smoothstep edge read as a pointed V.
                ellipse = 1.0 - math.sqrt(
                    max(1.0 - fraction * fraction, 0.0)
                )
                return neck_low + (z_top - neck_low) * ellipse
            fraction = min(
                max(
                    (y_abs - neck_width)
                    / (shoulder_outer_width - neck_width),
                    0.0,
                ),
                1.0,
            )
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            return z_top - 0.027 * smooth

        def build_piece(
            name: str,
            side_sign: float,
            z_start: float,
            z_end: float,
            left_edge,
            right_edge,
            *,
            across_segments: int,
            vertical_segments: int,
        ) -> None:
            points: list[tuple[float, float, float]] = []
            st: list[tuple[float, float]] = []
            for vertical in range(vertical_segments + 1):
                z = z_start + (z_end - z_start) * vertical / vertical_segments
                left, right = left_edge(z), right_edge(z)
                for across in range(across_segments + 1):
                    fraction = across / across_segments
                    y = left * (1.0 - fraction) + right * fraction
                    point, _ = panel_sample(side_sign, z, y)
                    points.append(point)
                    st.append((y / 0.11, (z - z0) / 0.11))
            piece_stride = across_segments + 1
            faces: list[tuple[int, ...]] = []
            for vertical in range(vertical_segments):
                for across in range(across_segments):
                    a = vertical * piece_stride + across
                    b, c = a + 1, a + piece_stride + 1
                    d = a + piece_stride
                    faces.append(
                        (a, b, c, d) if side_sign > 0.0 else (a, d, c, b)
                    )
            _mesh(
                self.stage,
                f"{parent}/{name}",
                points,
                faces,
                self._cloth,
                st=st,
            )

        def build_shoulder_piece(
            name: str,
            side_sign: float,
            y_sign: float,
            neck_low: float,
            neck_width: float,
        ) -> None:
            """Front/rear shoulder with a curved neck and dropped outer edge."""
            across_segments, vertical_segments = 32, 16
            points: list[tuple[float, float, float]] = []
            st: list[tuple[float, float]] = []
            for across in range(across_segments + 1):
                y_abs = shoulder_outer_width * across / across_segments
                y = y_sign * y_abs
                top = shoulder_top(y_abs, neck_low, neck_width)
                for vertical in range(vertical_segments + 1):
                    fraction = vertical / vertical_segments
                    z = neck_low + (top - neck_low) * fraction
                    point, _ = panel_sample(side_sign, z, y)
                    points.append(point)
                    st.append((y_abs / 0.11, (z - z0) / 0.11))
            stride = vertical_segments + 1
            faces: list[tuple[int, ...]] = []
            for across in range(across_segments):
                for vertical in range(vertical_segments):
                    a = across * stride + vertical
                    face = (a, a + stride, a + stride + 1, a + 1)
                    faces.append(face if side_sign * y_sign > 0.0 else tuple(reversed(face)))
            _mesh(
                self.stage,
                f"{parent}/{name}",
                points,
                faces,
                self._cloth,
                st=st,
            )

        for side_sign, name, neck_low, neck_width in (
            (1.0, "Front", front_neck_low, front_neck_width),
            (-1.0, "Back", 0.324, back_neck_width),
        ):
            build_piece(
                f"{name}BodyPanel",
                side_sign,
                z0,
                neck_low,
                lambda z: -outer_width(z),
                outer_width,
                across_segments=64,
                vertical_segments=42,
            )
            build_shoulder_piece(
                f"{name}LeftShoulder", side_sign, 1.0, neck_low, neck_width
            )
            build_shoulder_piece(
                f"{name}RightShoulder", side_sign, -1.0, neck_low, neck_width
            )

        # Close only the body side seams below the arm openings.
        seam_rings = 28
        for side_name, y_sign in (("Left", 1.0), ("Right", -1.0)):
            points = []
            st = []
            for z_index in range(seam_rings + 1):
                z = z0 + (armhole_base - z0) * z_index / seam_rings
                y = y_sign * outer_width(z)
                for side_sign in (1.0, -1.0):
                    point, _ = panel_sample(
                        side_sign, z, y, surface_offset=0.0008
                    )
                    points.append(point)
                    st.append((side_sign, (z - z0) / 0.11))
            faces = [
                (2 * index, 2 * index + 1, 2 * index + 3, 2 * index + 2)
                for index in range(seam_rings)
            ]
            _mesh(
                self.stage,
                f"{parent}/{side_name}SideSeam",
                points,
                faces,
                self._strap,
                st=st,
            )

        # Two shoulder bridges join the front and back pattern pieces while
        # preserving independent neck and arm openings.
        bridge_across, bridge_depth = 12, 8
        for side_name, y_sign in (("Left", 1.0), ("Right", -1.0)):
            points = []
            st = []
            y_inner, y_outer = front_neck_width, shoulder_outer_width
            for depth in range(bridge_depth + 1):
                fraction = depth / bridge_depth
                for across in range(bridge_across + 1):
                    y = y_sign * (
                        y_inner + (y_outer - y_inner) * across / bridge_across
                    )
                    front_top = shoulder_top(
                        abs(y), front_neck_low, front_neck_width
                    )
                    back_top = shoulder_top(abs(y), 0.324, back_neck_width)
                    front_point, _ = panel_sample(1.0, front_top, y)
                    back_point, _ = panel_sample(-1.0, back_top, y)
                    top = front_top * (1.0 - fraction) + back_top * fraction
                    points.append(
                        (
                            front_point[0] * (1.0 - fraction)
                            + back_point[0] * fraction,
                            y,
                            top + 0.0025 * math.sin(math.pi * fraction),
                        )
                    )
                    st.append(
                        ((y_sign * y - y_inner) / 0.11, fraction * 1.5)
                    )
            bridge_stride = bridge_across + 1
            faces = []
            for depth in range(bridge_depth):
                for across in range(bridge_across):
                    a = depth * bridge_stride + across
                    faces.append(
                        (a, a + 1, a + bridge_stride + 1, a + bridge_stride)
                    )
            _mesh(
                self.stage,
                f"{parent}/{side_name}ShoulderBridge",
                points,
                faces,
                self._cloth,
                st=st,
            )

        # The front and rear scoop boundaries plus the two shoulder bridges
        # form the open neckline.  Do not add a detached vertical collar: it
        # closes the silhouette visually and recreates the old shield shape.
        # Add a narrow fabric binding on both scoop edges, matching the sewn
        # round collar visible on the physical garment.
        for name, side_sign, neck_low, neck_width in (
            ("Front", 1.0, front_neck_low, front_neck_width),
            ("Back", -1.0, 0.324, back_neck_width),
        ):
            collar_points: list[tuple[float, float, float]] = []
            collar_st: list[tuple[float, float]] = []
            collar_segments = 40
            for band in (0.0, 1.0):
                for index in range(collar_segments + 1):
                    y = (
                        -neck_width
                        + 2.0 * neck_width * index / collar_segments
                    )
                    z_edge = shoulder_top(abs(y), neck_low, neck_width)
                    z = max(z_edge - 0.010 * band, neck_low)
                    point, _ = panel_sample(
                        side_sign, z, y, surface_offset=0.0008
                    )
                    collar_points.append(point)
                    collar_st.append((index / collar_segments, 0.10 * band))
            collar_stride = collar_segments + 1
            collar_faces = [
                (index, index + 1, collar_stride + index + 1, collar_stride + index)
                for index in range(collar_segments)
            ]
            _mesh(
                self.stage,
                f"{parent}/{name}NeckBinding",
                collar_points,
                collar_faces,
                self._strap,
                st=collar_st,
            )

        sensor_points: list[tuple[float, float, float]] = []
        sensor_st: list[tuple[float, float]] = []
        sensor_rows, sensor_cols = 32, 24
        for vertical in range(sensor_rows + 1):
            height_fraction = vertical / sensor_rows
            z = 0.092 + (0.307 - 0.092) * height_fraction
            for across in range(sensor_cols + 1):
                y = -0.106 + 0.212 * across / sensor_cols
                lower_edge_drop = (1.0 - height_fraction) ** 2 * (
                    0.006
                    + 0.003
                    * math.sin(math.pi * across / sensor_cols + 0.35)
                )
                point, _ = panel_sample(
                    -1.0, z - lower_edge_drop, y, surface_offset=0.0008
                )
                sensor_points.append(point)
                sensor_st.append(
                    (2.0 * across / sensor_cols, 2.3 * vertical / sensor_rows)
                )
        sensor_stride = sensor_cols + 1
        sensor_faces = []
        for vertical in range(sensor_rows):
            for across in range(sensor_cols):
                a = vertical * sensor_stride + across
                sensor_faces.append(
                    (a, a + sensor_stride, a + sensor_stride + 1, a + 1)
                )
        _mesh(
            self.stage,
            f"{parent}/BackSensorPanel",
            sensor_points,
            sensor_faces,
            self._sensor_cloth,
            st=sensor_st,
        )

        # The real acquisition garment is secured by two broad vertical rear
        # webbings.  Keep them kinematic and conformal to the same back panel;
        # they are visual structure only and do not alter tactile channels.
        for strap_index, y_sign in enumerate((-1.0, 1.0)):
            strap_width = 0.026
            strap_points: list[tuple[float, float, float]] = []
            strap_st: list[tuple[float, float]] = []
            strap_segments = 32
            for vertical in range(strap_segments + 1):
                height_fraction = vertical / strap_segments
                z = 0.064 + (0.326 - 0.064) * height_fraction
                y_center = y_sign * (0.098 + 0.016 * height_fraction)
                for edge in (-0.5, 0.5):
                    point, _ = panel_sample(
                        -1.0,
                        z,
                        y_center + edge * strap_width,
                        surface_offset=0.0028,
                    )
                    strap_points.append(point)
                    strap_st.append((edge + 0.5, 2.4 * vertical / strap_segments))
            strap_faces = [
                (2 * index, 2 * index + 1, 2 * index + 3, 2 * index + 2)
                for index in range(strap_segments)
            ]
            _mesh(
                self.stage,
                f"{parent}/BackHarnessStrap_{strap_index}",
                strap_points,
                strap_faces,
                self._strap,
                st=strap_st,
            )

        # A rear mounting bar is present in the supplied physical reference.
        # Model only the rigid bar, not unrecorded cable motion.
        mount_bar = UsdGeom.Cylinder.Define(
            self.stage, f"{parent}/BackMountBar"
        )
        mount_bar.CreateAxisAttr("Y")
        mount_bar.CreateRadiusAttr(0.011)
        mount_bar.CreateHeightAttr(0.264)
        UsdGeom.Xformable(mount_bar.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(-0.112, 0.0, 0.166)
        )
        UsdShade.MaterialBindingAPI(mount_bar.GetPrim()).Bind(self._lens)

        # The photographed G1 exposes a white chest shell through the broad
        # scoop neck.  Keep this separate from the cloth so the opening reads
        # as an opening rather than another black armour plate.
        chest_points = [
            (0.070, -0.086, 0.331),
            (0.070, -0.070, 0.314),
            (0.070, -0.040, 0.301),
            (0.070, 0.000, 0.297),
            (0.070, 0.040, 0.301),
            (0.070, 0.070, 0.314),
            (0.070, 0.086, 0.331),
        ]
        _mesh(
            self.stage,
            f"{parent}/PhotoChestInset",
            chest_points,
            [tuple(range(len(chest_points)))],
            self._chest_shell,
            st=[
                ((point[1] + 0.086) / 0.172, (point[2] - 0.297) / 0.034)
                for point in chest_points
            ],
        )

        for key, side_sign, width, height, z_center in (
            # Physical panel dimensions from the JuQiao layout.  The previous
            # 240 mm width exaggerated the vest into a broad armour plate.
            ("front_chest", 1.0, 0.208, 0.188, 0.205),
            ("back", -1.0, 0.208, 0.180, 0.205),
        ):
            grid = channels_for_region(key, self.calibration)
            rows, cols = len(grid), len(grid[0])
            gap = 0.0012
            cell_y = width / cols
            cell_z = height / rows
            for row, values in enumerate(grid):
                for col, channel in enumerate(values):
                    # Front camera screen-left is robot-right (-Y); rear screen-left is +Y.
                    direction = 1.0 if key == "back" else -1.0
                    y = direction * ((col + 0.5) * cell_y - width / 2)
                    z = z_center + height / 2 - (row + 0.5) * cell_z
                    point, normal = panel_sample(side_sign, z, y)
                    surface_x, surface_y, _ = point
                    normal_x, normal_y, _ = normal
                    # The rear sensor panel is itself a thin layer over the
                    # base shirt, so its recorded heat decals must sit above
                    # that layer rather than z-fight just underneath it.
                    taxel_offset = 0.00115 if key == "back" else 0.00065
                    center = (
                        surface_x + taxel_offset * normal_x,
                        surface_y + taxel_offset * normal_y,
                        z,
                    )
                    normal_angle = math.degrees(math.atan2(normal_y, normal_x))
                    self._new_taxel(
                        parent,
                        "vest",
                        channel,
                        row,
                        col,
                        center,
                        (0.0009, cell_y / 2 - gap, cell_z / 2 - gap),
                        normal_angle,
                        source="channels: JuQiao V2.3 p15-p17 + repository; surface: static garment proxy",
                    )

    def _build_vest_arms(self) -> None:
        upper_cinches = ((0.667, 0.0045), (0.313, 0.0045))
        for side in ("left", "right"):
            fold_phase = 0.28 if side == "left" else -0.47
            upper_fullness = (
                (
                    (0.100, 0.0035, 0.080),
                    (0.365, 0.0055, 0.110),
                    (0.760, 0.0045, 0.100),
                )
                if side == "left"
                else (
                    (0.125, 0.0040, 0.090),
                    (0.395, 0.0050, 0.100),
                    (0.790, 0.0048, 0.115),
                )
            )
            shoulder_parent = f"{ROBOT_ROOT}/{side}_shoulder_pitch_link/PhotoShoulder"
            shoulder = _puffed_shoulder_shell(
                self.stage,
                shoulder_parent,
                self._sleeve_cloth,
                phase=0.4 if side == "left" else -0.7,
            )
            UsdGeom.Xformable(shoulder.GetPrim()).AddTranslateOp().Set(
                Gf.Vec3d(0.0, 0.002 if side == "left" else -0.002, 0.0)
            )
            link = f"{ROBOT_ROOT}/{side}_shoulder_yaw_link"
            parent = f"{link}/VestShortSleeve"
            UsdGeom.Xform.Define(self.stage, parent)
            keys = (f"{side}_shoulder", f"{side}_arm")
            for band, key in enumerate(keys):
                grid = channels_for_region(key, self.calibration)
                for row, values in enumerate(grid):
                    for col, channel in enumerate(values):
                        theta = math.radians(-70 + col * (140 / 3))
                        z = 0.025 - band * 0.046 - row * 0.020
                        fraction = min(max((z + 0.140) / 0.240, 0.0), 1.0)
                        radius = _gathered_radius(
                            0.050,
                            -0.004,
                            0.006,
                            fraction,
                            theta,
                            upper_cinches,
                            upper_fullness,
                            fold_phase,
                        ) + 0.0008
                        self._new_taxel(
                            parent,
                            "vest",
                            channel,
                            row,
                            col,
                            (radius * math.cos(theta), radius * math.sin(theta), z),
                            (0.0009, 0.0125, 0.009),
                            math.degrees(theta),
                            source="JuQiao V2.3 p16-p17 + JuQiao/jq_tactile_skin/mappings.py",
                        )

    def _build_sleeve(self, side: str) -> None:
        grid = sleeve_channel_grid(side, self.calibration)
        upper_cinches = ((0.667, 0.0045), (0.313, 0.0045))
        forearm_cinches = ((0.373, 0.0040), (0.776, 0.0040))
        if side == "left":
            upper_fullness = (
                (0.100, 0.0035, 0.080),
                (0.365, 0.0055, 0.110),
                (0.760, 0.0045, 0.100),
            )
            forearm_fullness = (
                (0.180, 0.0030, 0.090),
                (0.565, 0.0048, 0.115),
                (0.895, 0.0035, 0.070),
            )
        else:
            upper_fullness = (
                (0.125, 0.0040, 0.090),
                (0.395, 0.0050, 0.100),
                (0.790, 0.0048, 0.115),
            )
            forearm_fullness = (
                (0.205, 0.0033, 0.085),
                (0.605, 0.0045, 0.105),
                (0.875, 0.0038, 0.075),
            )
        fold_phase = 0.28 if side == "left" else -0.47
        for col in range(16):
            upper = col < 8
            link_name = f"{side}_shoulder_yaw_link" if upper else f"{side}_elbow_link"
            parent = f"{ROBOT_ROOT}/{link_name}/TactileSleeve"
            if not self.stage.GetPrimAtPath(parent):
                UsdGeom.Xform.Define(self.stage, parent)
                # The shell is split across rigid links so it follows replayed elbow motion.
                shell_center = (
                    Gf.Vec3d(0.0, 0.0, -0.020)
                    if upper
                    else Gf.Vec3d(0.0845, 0.0, 0.0)
                )
                _cylinder_shell(
                    self.stage,
                    f"{parent}/Fabric",
                    axis="Z" if upper else "X",
                    radius=0.050 if upper else 0.047,
                    height=0.240 if upper else 0.310,
                    center=shell_center,
                    material=self._sleeve_cloth,
                    axial_segments=32,
                    taper=-0.004 if upper else 0.004,
                    wrinkle=0.006,
                    u_repeats=3.0,
                    v_repeats=2.20 if upper else 2.65,
                    close_positive_end=upper,
                    cinches=upper_cinches if upper else forearm_cinches,
                    fullness=upper_fullness if upper else forearm_fullness,
                    fold_phase=fold_phase,
                    end_wave=0.0 if upper else 0.006,
                )
                if not upper:
                    _elbow_bellows_shell(
                        self.stage,
                        f"{parent}/ElbowGusset",
                        self._sleeve_cloth,
                )
                band_centers = (0.020, -0.065) if upper else (0.045, 0.170)
                for band, axial_center in enumerate(band_centers):
                    _sleeve_band_shell(
                        self.stage,
                        f"{parent}/Strap_{band}",
                        axis="Z" if upper else "X",
                        axial_center=axial_center,
                        body_center=-0.020 if upper else 0.0845,
                        body_height=0.240 if upper else 0.310,
                        radius=0.050 if upper else 0.047,
                        taper=-0.004 if upper else 0.004,
                        wrinkle=0.006,
                        cinches=upper_cinches if upper else forearm_cinches,
                        fullness=upper_fullness if upper else forearm_fullness,
                        fold_phase=fold_phase,
                        height=0.024,
                        material=self._strap,
                    )

            local_col = col if upper else col - 8
            for row in range(16):
                channel = grid[row][col]
                theta = 2.0 * math.pi * row / 16.0
                if upper:
                    z = 0.002 - local_col * 0.0165
                    fraction = min(max((z + 0.140) / 0.240, 0.0), 1.0)
                    radius = _gathered_radius(
                        0.050,
                        -0.004,
                        0.006,
                        fraction,
                        theta,
                        upper_cinches,
                        upper_fullness,
                        fold_phase,
                    ) + 0.0008
                    center = (radius * math.cos(theta), radius * math.sin(theta), z)
                    half_scale = (0.0009, 0.0072, 0.0062)
                    rotate_z = math.degrees(theta)
                    rotate_x = 0.0
                else:
                    # The G1 elbow-link geometry runs along local +X, not local -Z.
                    # This was verified from the USD untransformed bounds:
                    # x=[-0.030, 0.100], y/z ~= +/-0.04 m.
                    x = 0.002 + local_col * 0.0165
                    fraction = min(max((x + 0.0705) / 0.310, 0.0), 1.0)
                    radius = _gathered_radius(
                        0.047,
                        0.004,
                        0.006,
                        fraction,
                        theta,
                        forearm_cinches,
                        forearm_fullness,
                        fold_phase,
                    ) + 0.0008
                    center = (x, radius * math.cos(theta), radius * math.sin(theta))
                    half_scale = (0.0062, 0.0009, 0.0072)
                    rotate_z = 0.0
                    rotate_x = math.degrees(theta)
                self._new_taxel(
                    parent,
                    f"{side}_arm",
                    channel,
                    row,
                    col,
                    center,
                    half_scale,
                    rotate_z,
                    rotate_x,
                    source="ARM_REGION + G1 USD link-local bounds; sleeve seam/proximal edge configurable",
                )

    def _build_sensor_head(self) -> None:
        parent = f"{ROBOT_ROOT}/torso_link/PhotoReferenceHead"
        UsdGeom.Xform.Define(self.stage, parent)
        mesh_dir = Path(__file__).resolve().parents[1] / "data" / "robots" / "g1" / "meshes"
        # Keep the repository USD head as the visible silhouette.  Earlier
        # versions added a large ellipsoid here and doubled the head size.
        # Only the repository D455 housing and photo-matched light ring are
        # layered onto the original head.
        # A dark face backing sits immediately behind the front accessories.
        # From the front it is the black face cavity; from the rear it masks
        # the camera and LED exactly as the physical helmet shell does.
        backing_points = [
            (
                0.100,
                0.059 * math.cos(2.0 * math.pi * index / 64),
                0.438 + 0.075 * math.sin(2.0 * math.pi * index / 64),
            )
            for index in range(64)
        ]
        _mesh(
            self.stage,
            f"{parent}/FaceBacking",
            backing_points,
            [tuple(range(64))],
            self._lens,
        )
        camera_mesh = _binary_stl_mesh(
            self.stage,
            f"{parent}/D455Housing",
            mesh_dir / "d455_link.STL",
            self._camera_white,
            translate=(0.105, 0.0, 0.505),
        )
        if camera_mesh is None:
            _cube(self.stage, f"{parent}/StereoBar", (0.125, 0.0, 0.495), (0.018, 0.058, 0.018), self._camera_white)
        else:
            UsdGeom.Xformable(camera_mesh.GetPrim()).AddScaleOp().Set(
                Gf.Vec3f(0.76, 0.91, 0.76)
            )
        for side, y in (("R", -0.040), ("L", 0.040)):
            lens = UsdGeom.Sphere.Define(self.stage, f"{parent}/Lens_{side}")
            lens.CreateRadiusAttr(0.009)
            xf = UsdGeom.Xformable(lens.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(0.157, y, 0.494))
            xf.AddScaleOp().Set(Gf.Vec3f(0.35, 1.0, 1.0))
            UsdShade.MaterialBindingAPI(lens.GetPrim()).Bind(self._lens)
        _cube(self.stage, f"{parent}/CameraSupport", (0.108, 0.0, 0.428), (0.005, 0.006, 0.043), self._strap)
        # The physical LED is a front-facing trim set into the face opening,
        # not a free-standing torus.  A single-sided ribbon keeps its correct
        # front silhouette while the rear helmet naturally hides it.
        ring_points: list[tuple[float, float, float]] = []
        ring_st: list[tuple[float, float]] = []
        ring_faces: list[tuple[int, ...]] = []
        major_segments = 64
        for major in range(major_segments + 1):
            fraction = major / major_segments
            angle = 2.0 * math.pi * fraction
            ring_points.extend(
                (
                    (0.101, 0.0525 * math.cos(angle), 0.438 + 0.0685 * math.sin(angle)),
                    (0.101, 0.0570 * math.cos(angle), 0.438 + 0.0730 * math.sin(angle)),
                )
            )
            ring_st.extend(((fraction, 0.0), (fraction, 1.0)))
        for major in range(major_segments):
            inner = 2 * major
            next_inner = inner + 2
            ring_faces.append(
                (inner, inner + 1, next_inner + 1, next_inner)
            )
        ring = _mesh(
            self.stage,
            f"{parent}/CyanRing",
            ring_points,
            ring_faces,
            self._cyan,
            st=ring_st,
        )
        ring.CreateDoubleSidedAttr(False)

    def update(
        self,
        tactile: dict[str, Iterable[int]],
        vmax: float | dict[str, float] | None = None,
    ) -> None:
        arrays = {name: tuple(int(value) for value in values) for name, values in tactile.items()}
        for taxel in self.taxels:
            values = arrays.get(taxel.device)
            value = values[taxel.channel - 1] if values and len(values) >= taxel.channel else 0
            device_vmax = vmax.get(taxel.device, 1.0) if isinstance(vmax, dict) else vmax
            active = self.heat_style.active(value)
            if taxel.last_active != active:
                if active:
                    taxel.imageable.MakeVisible()
                else:
                    taxel.imageable.MakeInvisible()
                taxel.last_active = active
            if not active:
                taxel.last_value = value
                taxel.last_vmax = device_vmax
                continue
            if taxel.last_value == value and taxel.last_vmax == device_vmax:
                continue

            color = self.heat_style.color(value, device_vmax)
            taxel.material.GetInput("diffuseColor").Set(Gf.Vec3f(*color))
            glow = self.heat_style.level(value, device_vmax)
            emissive = 0.7 + 2.1 * glow
            taxel.material.GetInput("emissiveColor").Set(
                Gf.Vec3f(*(component * emissive for component in color))
            )
            taxel.last_value = value
            taxel.last_vmax = device_vmax
