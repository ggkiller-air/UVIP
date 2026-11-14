#!/usr/bin/env python3
"""Standalone Isaac Sim 5.1/6.0.1 surface-deformable cloth smoke benchmark.

This intentionally does not import or modify the tactile replay/viewer stack.  The
scene follows Isaac Sim's SurfaceDeformableDemo: a triangular surface deformable
with a PhysX surface material.  A thin static bar attaches the top edge and a
static capsule provides a simple collision target.

Run with Isaac Sim's Python, for example::

    /home/yons/xingze/isaacsim/python.sh \
        gear_sonic/scripts/benchmark_surface_cloth.py --headless --seconds 10
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run without a viewport (the benchmark is always headless).",
    )
    parser.add_argument(
        "--seconds", type=float, default=10.0, help="Simulated seconds to benchmark."
    )
    parser.add_argument("--hz", type=int, default=120, help="Physics steps per simulated second.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=25,
        help="Grid vertices along each cloth axis.",
    )
    args, unknown = parser.parse_known_args()
    invalid_unknown = [value for value in unknown if not value.startswith("--/")]
    if invalid_unknown:
        parser.error(f"unrecognized arguments: {' '.join(invalid_unknown)}")
    if (
        not math.isfinite(args.seconds)
        or args.seconds <= 0
        or args.hz <= 0
        or args.resolution < 4
    ):
        parser.error("--seconds and --hz must be positive; --resolution must be at least 4")
    return args


ARGS = _parse_args()


def _report(message: str) -> None:
    print(message, flush=True)


def _enable_local_torch_fallback() -> str | None:
    """Handle this workstation's nonstandard ``torch.bak`` Isaac bundle without modifying it."""
    if importlib.util.find_spec("torch") is not None:
        return None
    isaac_root = os.environ.get("ISAAC_PATH")
    if not isaac_root:
        return None
    prebundle = os.path.join(isaac_root, "exts", "omni.isaac.ml_archive", "pip_prebundle")
    if not os.path.isdir(os.path.join(prebundle, "torch.bak")):
        return None
    shim = os.path.join(tempfile.gettempdir(), "isaac_surface_cloth_runtime_shim")
    os.makedirs(shim, exist_ok=True)
    for package in ("torch", "torchvision", "nvidia"):
        source = os.path.join(prebundle, f"{package}.bak")
        if os.path.isdir(source):
            destination = os.path.join(shim, package)
            if not os.path.lexists(destination):
                os.symlink(source, destination, target_is_directory=True)
            elif os.path.realpath(destination) != os.path.realpath(source):
                raise RuntimeError(f"Unexpected package at runtime shim path: {destination}")
    sys.path.insert(0, shim)
    return shim


def _simulation_app_extra_args() -> list[str]:
    """Return only the compatibility settings needed by this Isaac install."""
    extra_args = ["--/app/useFabricSceneDelegate=0"]
    version_path = os.path.join(os.environ.get("ISAAC_PATH", ""), "VERSION")
    try:
        major = int(open(version_path, encoding="utf-8").read().strip().split(".", 1)[0])
    except (OSError, ValueError):
        major = 5
    if major < 6:
        extra_args.append("--/persistent/physics/enableDeformableBeta=true")
    return extra_args


def _process_gpu_memory_mb() -> float | None:
    """Return this process' current NVIDIA compute memory, if nvidia-smi can report it."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        used_mb = 0.0
        found = False
        for line in result.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == os.getpid():
                used_mb += float(fields[1])
                found = True
        return used_mb if found else None
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def _make_grid_mesh(stage, path: str, resolution: int, width: float, depth: float, height: float):
    import numpy as np
    from pxr import Gf, UsdGeom, Vt

    xs = np.linspace(-0.5 * width, 0.5 * width, resolution)
    ys = np.linspace(-0.5 * depth, 0.5 * depth, resolution)
    points = [Gf.Vec3f(float(x), float(y), height) for y in ys for x in xs]
    triangles: list[int] = []
    for row in range(resolution - 1):
        for col in range(resolution - 1):
            lower_left = row * resolution + col
            lower_right = lower_left + 1
            upper_left = lower_left + resolution
            upper_right = upper_left + 1
            triangles.extend((lower_left, lower_right, upper_right))
            triangles.extend((lower_left, upper_right, upper_left))

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(triangles))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * (len(triangles) // 3)))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(0.15, 0.35, 0.95)])
    return mesh, np.asarray(points, dtype=np.float32)


def _capsule_clearance(positions, center, radius: float, cylindrical_height: float):
    """Signed point distance to an X-axis capsule; negative values are inside."""
    import numpy as np

    relative = positions - center
    closest_x = np.clip(relative[:, 0], -0.5 * cylindrical_height, 0.5 * cylindrical_height)
    radial = relative.copy()
    radial[:, 0] -= closest_x
    return np.linalg.norm(radial, axis=1) - radius


def _run(simulation_app) -> bool:
    import carb
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import DeformablePrim
    from omni.physx import get_physx_cooking_interface
    from omni.physx.scripts import deformableUtils, physicsUtils
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, Vt

    dt = 1.0 / ARGS.hz
    step_count = int(round(ARGS.seconds * ARGS.hz))
    simulated_seconds = step_count * dt

    world = World(
        physics_dt=dt,
        rendering_dt=dt,
        stage_units_in_meters=1.0,
        backend="numpy",
        device="cuda:0",
    )
    stage = world.stage
    UsdGeom.Xform.Define(stage, "/World")

    physics_context = world.get_physics_context()
    physics_scene_prim = stage.GetPrimAtPath(physics_context.prim_path)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(physics_scene_prim)
    physx_scene.GetTimeStepsPerSecondAttr().Set(ARGS.hz)
    physx_scene.GetGpuMaxDeformableSurfaceContactsAttr().Set(4 * 1024 * 1024)

    cloth_path = "/World/SurfaceCloth"
    skin_path = f"{cloth_path}/Skin"
    simulation_mesh_path = f"{cloth_path}/SimulationMesh"
    cloth_width = 1.20
    cloth_depth = 1.40
    cloth_height = 1.38
    cloth_root = UsdGeom.Xform.Define(stage, cloth_path)
    _, authored_points = _make_grid_mesh(
        stage, skin_path, ARGS.resolution, cloth_width, cloth_depth, cloth_height
    )
    if not deformableUtils.create_auto_surface_deformable_hierarchy(
        stage,
        root_prim_path=Sdf.Path(cloth_path),
        simulation_mesh_path=Sdf.Path(simulation_mesh_path),
        cooking_src_mesh_path=Sdf.Path(skin_path),
        cooking_src_simplification_enabled=False,
        set_visibility_with_guide_purpose=True,
    ):
        raise RuntimeError("Failed to create the surface-deformable hierarchy")
    if not get_physx_cooking_interface().cook_auto_deformable_body(cloth_path):
        raise RuntimeError("Failed to cook the surface-deformable hierarchy")

    rest_offset = 0.005
    contact_offset = 0.015
    cloth_prim = cloth_root.GetPrim()
    cloth_prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
    cloth_prim.GetAttribute("omniphysics:mass").Set(0.20)
    cloth_prim.GetAttribute("physxDeformableBody:selfCollision").Set(True)
    cloth_prim.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
    cloth_prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(16)
    cloth_prim.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Set(4)
    cloth_prim.GetAttribute("physxDeformableBody:collisionIterationMultiplier").Set(4)
    cloth_prim.GetAttribute("physxDeformableBody:maxLinearVelocity").Set(contact_offset * ARGS.hz)
    simulation_mesh_prim = stage.GetPrimAtPath(simulation_mesh_path)
    collision_api = PhysxSchema.PhysxCollisionAPI.Apply(simulation_mesh_prim)
    collision_api.GetRestOffsetAttr().Set(rest_offset)
    collision_api.GetContactOffsetAttr().Set(contact_offset)

    material_path = Sdf.Path("/World/SurfaceClothMaterial")
    if not deformableUtils.add_surface_deformable_material(
        stage,
        material_path,
        dynamic_friction=0.35,
        youngs_modulus=5.0e5,
        poissons_ratio=0.30,
        surface_thickness=0.01,
        surface_bend_stiffness=0.5,
    ):
        raise RuntimeError("Failed to create the surface-deformable material")
    physicsUtils.add_physics_material_to_prim(stage, cloth_prim, material_path)
    material_prim = stage.GetPrimAtPath(material_path)
    material_prim.ApplyAPI("PhysxSurfaceDeformableMaterialAPI")
    material_prim.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(0.02)
    material_prim.GetAttribute("physxDeformableMaterial:bendDamping").Set(0.02)

    anchor_path = Sdf.Path("/World/FixedEdge")
    anchor_y = 0.5 * cloth_depth
    anchor = UsdGeom.Xform.Define(stage, anchor_path)
    anchor_body = UsdPhysics.RigidBodyAPI.Apply(anchor.GetPrim())
    anchor_body.CreateRigidBodyEnabledAttr(True)
    anchor_body.CreateKinematicEnabledAttr(True)
    anchor_visual = UsdGeom.Cube.Define(stage, anchor_path.AppendChild("Visual"))
    anchor_visual.CreateSizeAttr(1.0)
    anchor_visual.CreateDisplayColorAttr().Set([Gf.Vec3f(0.25, 0.25, 0.25)])
    anchor_visual_xf = UsdGeom.Xformable(anchor_visual.GetPrim())
    anchor_visual_xf.AddTranslateOp().Set(Gf.Vec3f(0.0, anchor_y, cloth_height))
    anchor_visual_xf.AddScaleOp().Set(Gf.Vec3f(cloth_width + 0.08, 0.08, 0.08))

    simulation_mesh = UsdGeom.Mesh(simulation_mesh_prim)
    simulation_points = np.asarray(simulation_mesh.GetPointsAttr().Get(), dtype=np.float32)
    top_indices = np.flatnonzero(
        simulation_points[:, 1] > float(simulation_points[:, 1].max()) - 1.0e-5
    )
    if top_indices.size != ARGS.resolution:
        raise RuntimeError(f"Expected {ARGS.resolution} fixed-edge nodes, got {top_indices.size}")

    attachment_path = Sdf.Path("/World/FixedEdgeAttachment")
    attachment_prim = stage.DefinePrim(attachment_path, "OmniPhysicsVtxXformAttachment")
    attachment_prim.GetAttribute("omniphysics:attachmentEnabled").Set(True)
    attachment_prim.GetRelationship("omniphysics:src0").SetTargets([Sdf.Path(simulation_mesh_path)])
    attachment_prim.GetRelationship("omniphysics:src1").SetTargets([anchor_path])
    attachment_prim.GetAttribute("omniphysics:vtxIndicesSrc0").Set(
        Vt.IntArray(top_indices.tolist())
    )
    attachment_prim.GetAttribute("omniphysics:localPositionsSrc1").Set(
        Vt.Vec3fArray(
            [
                Gf.Vec3f(*(float(value) for value in simulation_points[index]))
                for index in top_indices
            ]
        )
    )

    capsule_radius = 0.22
    capsule_height = 0.50
    capsule_center = np.array([0.0, -0.05, 1.00], dtype=np.float32)
    physicsUtils.add_collider_capsule(
        stage,
        "/World/CollisionCapsule",
        radius=capsule_radius,
        height=capsule_height,
        axis="X",
        position=Gf.Vec3f(*capsule_center.tolist()),
        color=Gf.Vec3f(0.9, 0.35, 0.1),
    )
    physicsUtils.add_ground_plane(
        stage,
        "/World/Ground",
        "Z",
        4.0,
        Gf.Vec3f(0.0, 0.0, 0.0),
        Gf.Vec3f(0.15, 0.15, 0.15),
    )

    cloth = DeformablePrim(cloth_path, deformable_type="surface")
    simulation_app.update()
    world.reset()
    if not cloth.is_physics_tensor_entity_valid():
        raise RuntimeError("Surface deformable did not produce a valid physics tensor view")

    def read_positions() -> np.ndarray:
        simulation_positions, _, _ = cloth.get_nodal_positions()
        return simulation_positions.numpy()[0].copy()

    initial_positions = read_positions()
    if initial_positions.shape != authored_points.shape:
        raise RuntimeError(
            f"Unexpected nodal shape {initial_positions.shape}; expected {authored_points.shape}"
        )
    top_row = initial_positions[:, 1] > float(initial_positions[:, 1].max()) - 1.0e-5
    free_row = initial_positions[:, 1] < float(initial_positions[:, 1].min()) + 1.0e-5

    finite = bool(np.isfinite(initial_positions).all())
    minimum_clearance = float("inf")
    maximum_node_penetration = 0.0
    ground_minimum_clearance = float("inf")
    ground_maximum_node_penetration = 0.0
    anchor_maximum_drift = 0.0
    capsule_proximity_observed = False
    memory_before = _process_gpu_memory_mb()

    wall_start = time.perf_counter()
    final_positions = initial_positions
    for step in range(step_count):
        world.step(render=False)
        final_positions = read_positions()
        finite = finite and bool(np.isfinite(final_positions).all())
        if finite:
            clearance = _capsule_clearance(
                final_positions, capsule_center, capsule_radius, capsule_height
            )
            sampled_minimum = float(clearance.min())
            minimum_clearance = min(minimum_clearance, sampled_minimum)
            maximum_node_penetration = max(
                maximum_node_penetration,
                max(0.0, -sampled_minimum),
            )
            sampled_ground = float(final_positions[:, 2].min())
            ground_minimum_clearance = min(ground_minimum_clearance, sampled_ground)
            ground_maximum_node_penetration = max(
                ground_maximum_node_penetration,
                max(0.0, -sampled_ground),
            )
            sampled_anchor_drift = float(
                np.linalg.norm(
                    final_positions[top_row] - initial_positions[top_row],
                    axis=1,
                ).max()
            )
            anchor_maximum_drift = max(anchor_maximum_drift, sampled_anchor_drift)
            capsule_proximity_observed = (
                capsule_proximity_observed or sampled_minimum <= contact_offset
            )
    sampled_wall_seconds = time.perf_counter() - wall_start

    # A second reset separates PhysX stepping throughput from the deliberate
    # per-step GPU-to-CPU readback used by the correctness audit above.
    world.reset()
    physics_wall_start = time.perf_counter()
    for _ in range(step_count):
        world.step(render=False)
    physics_wall_seconds = time.perf_counter() - physics_wall_start
    physics_final_finite = bool(np.isfinite(read_positions()).all())
    memory_after = _process_gpu_memory_mb()

    free_edge_drop = float(
        initial_positions[free_row, 2].mean()
        - final_positions[free_row, 2].mean()
    )
    sampled_realtime_factor = simulated_seconds / sampled_wall_seconds
    physics_realtime_factor = simulated_seconds / physics_wall_seconds
    anchor_tolerance = 0.005
    node_penetration_tolerance = rest_offset + 0.001
    passed = (
        finite
        and physics_final_finite
        and anchor_maximum_drift <= anchor_tolerance
        and free_edge_drop >= 0.05
        and capsule_proximity_observed
        and maximum_node_penetration <= node_penetration_tolerance
        and ground_maximum_node_penetration <= node_penetration_tolerance
    )

    app_version = carb.settings.get_settings().get("/app/version") or "unknown"
    triangle_count = 2 * (ARGS.resolution - 1) ** 2
    _report(f"[surface-cloth] app_version={app_version} physics_device={world.device}")
    _report(
        f"[surface-cloth] nodes={len(initial_positions)} triangles={triangle_count} "
        f"fixed_nodes={int(top_row.sum())}"
    )
    _report(
        f"[surface-cloth] steps={step_count} simulated_s={simulated_seconds:.3f} "
        f"sampled_wall_s={sampled_wall_seconds:.3f} "
        f"sampled_realtime_factor={sampled_realtime_factor:.3f}"
    )
    _report(
        f"[surface-cloth] physics_only_wall_s={physics_wall_seconds:.3f} "
        f"physics_only_realtime_factor={physics_realtime_factor:.3f} "
        f"physics_final_finite={physics_final_finite}"
    )
    if memory_before is not None or memory_after is not None:
        _report(
            f"[surface-cloth] gpu_process_memory_mb_before={memory_before} "
            f"gpu_process_memory_mb_after={memory_after}"
        )
    else:
        _report("[surface-cloth] gpu_process_memory_mb=unavailable")
    _report(
        f"[surface-cloth] finite={finite} anchor_max_drift_m={anchor_maximum_drift:.6f} "
        f"anchor_tolerance_m={anchor_tolerance:.6f} free_edge_drop_m={free_edge_drop:.6f} "
        f"capsule_proximity_observed={capsule_proximity_observed}"
    )
    _report(
        f"[surface-cloth] capsule_min_node_clearance_m={minimum_clearance:.6f} "
        f"max_node_penetration_m={maximum_node_penetration:.6f} "
        f"node_tolerance_m={node_penetration_tolerance:.6f}"
    )
    _report(
        f"[surface-cloth] ground_min_node_clearance_m={ground_minimum_clearance:.6f} "
        f"ground_max_node_penetration_m={ground_maximum_node_penetration:.6f}"
    )
    _report(f"[surface-cloth] RESULT={'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    simulation_app = None
    try:
        _enable_local_torch_fallback()
        from isaacsim import SimulationApp

        simulation_app = SimulationApp(
            {
                "headless": True,
                "extra_args": _simulation_app_extra_args(),
            }
        )
        return 0 if _run(simulation_app) else 2
    except Exception:
        _report("[surface-cloth] RESULT=ERROR")
        traceback.print_exc()
        return 1
    finally:
        if simulation_app is not None:
            simulation_app.close()


raise SystemExit(main())
