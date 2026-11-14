#!/usr/bin/env python3
"""Isaac Sim 6.0.1 JuQiao torso-cloth and tactile-overlay prototype.

This is deliberately separate from the production G1 replay.  It simulates a
surface-deformable torso vest around a static torso proxy and renders the 48
front-chest plus 40 back channels already audited in the repository mapping.
The moving orange pad and its heat values are synthetic; they are not measured
force and they do not reconstruct cloth motion from tactile data.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import time
import traceback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--seconds",
        type=float,
        default=10.0,
        help="simulated seconds; 0 keeps the interactive window running",
    )
    parser.add_argument("--hz", type=int, default=120)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--screenshot-dir", type=Path)
    parser.add_argument(
        "--calibration",
        type=Path,
        help="optional tactile mapping calibration JSON",
    )
    parser.add_argument(
        "--allow-other-version",
        action="store_true",
        help="development only: bypass the Isaac Sim 6.0.1 version gate",
    )
    args, unknown = parser.parse_known_args()
    invalid = [value for value in unknown if not value.startswith("--/")]
    if invalid:
        parser.error(f"unrecognized arguments: {' '.join(invalid)}")
    if (
        not math.isfinite(args.seconds)
        or args.seconds < 0
        or args.hz <= 0
        or args.width <= 0
        or args.height <= 0
    ):
        parser.error("seconds must be finite and non-negative; hz/size must be positive")
    if args.headless and args.seconds == 0:
        parser.error("headless mode requires a finite positive --seconds")
    return args


ARGS = parse_args()


def simulation_app_extra_args() -> list[str]:
    extra_args = ["--/app/useFabricSceneDelegate=0"]
    version_path = Path(os.environ.get("ISAAC_PATH", "")) / "VERSION"
    try:
        major = int(version_path.read_text(encoding="utf-8").strip().split(".", 1)[0])
    except (OSError, ValueError):
        major = 6
    if major < 6:
        extra_args.append("--/persistent/physics/enableDeformableBeta=true")
    return extra_args


def process_gpu_memory_mb() -> float | None:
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
        for line in result.stdout.splitlines():
            pid, memory = (field.strip() for field in line.split(",", 1))
            if pid.isdigit() and int(pid) == os.getpid():
                return float(memory)
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        pass
    return None


def pad_position(simulated_time: float) -> tuple[float, float, float]:
    """Four-second smooth approach, hold, and retreat cycle."""
    phase = simulated_time % 4.0
    if phase < 1.0:
        blend = 0.0
    elif phase < 2.0:
        blend = phase - 1.0
        blend = blend * blend * (3.0 - 2.0 * blend)
    elif phase < 3.0:
        blend = 1.0
    else:
        blend = 4.0 - phase
        blend = blend * blend * (3.0 - 2.0 * blend)
    return (0.34 + (0.222 - 0.34) * blend, 0.03, 1.08)


def add_environment(stage) -> tuple[str, str]:
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    looks = UsdGeom.Xform.Define(stage, "/World/Looks")
    _ = looks
    floor_material = UsdShade.Material.Define(stage, "/World/Looks/Floor")
    floor_shader = UsdShade.Shader.Define(stage, "/World/Looks/Floor/PreviewSurface")
    floor_shader.CreateIdAttr("UsdPreviewSurface")
    floor_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.055, 0.065, 0.085)
    )
    floor_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
    floor_material.CreateSurfaceOutput().ConnectToSource(
        floor_shader.ConnectableAPI(), "surface"
    )
    floor = UsdGeom.Cube.Define(stage, "/World/StudioFloor")
    floor.CreateSizeAttr(2.0)
    floor_xf = UsdGeom.Xformable(floor.GetPrim())
    floor_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.70))
    floor_xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.02))
    UsdShade.MaterialBindingAPI(floor.GetPrim()).Bind(floor_material)

    for path, x, visible in (
        ("/World/FrontBackdrop", -0.65, True),
        ("/World/BackBackdrop", 0.65, False),
    ):
        backdrop = UsdGeom.Cube.Define(stage, path)
        backdrop.CreateSizeAttr(2.0)
        backdrop.CreateDisplayColorAttr().Set([Gf.Vec3f(0.12, 0.15, 0.20)])
        backdrop_xf = UsdGeom.Xformable(backdrop.GetPrim())
        backdrop_xf.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 1.25))
        backdrop_xf.AddScaleOp().Set(Gf.Vec3f(0.02, 1.0, 0.65))
        if not visible:
            UsdGeom.Imageable(backdrop.GetPrim()).MakeInvisible()

    key = UsdLux.DiskLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(4300.0)
    key.CreateRadiusAttr(0.8)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.90, 0.80))
    key_xf = UsdGeom.Xformable(key.GetPrim())
    key_xf.AddTranslateOp().Set(Gf.Vec3d(0.9, -0.8, 1.8))
    key_xf.AddRotateXYZOp().Set(Gf.Vec3f(20.0, 55.0, 35.0))
    fill = UsdLux.SphereLight.Define(stage, "/World/FillLight")
    fill.CreateIntensityAttr(1500.0)
    fill.CreateRadiusAttr(0.25)
    fill.CreateColorAttr(Gf.Vec3f(0.55, 0.72, 1.0))
    UsdGeom.Xformable(fill.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.1, 0.8, 1.4))
    back_key = UsdLux.SphereLight.Define(stage, "/World/BackKeyLight")
    back_key.CreateIntensityAttr(2500.0)
    back_key.CreateRadiusAttr(0.30)
    back_key.CreateColorAttr(Gf.Vec3f(0.62, 0.76, 1.0))
    UsdGeom.Xformable(back_key.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(-0.8, -0.35, 1.45)
    )
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(650.0)
    dome.CreateColorAttr(Gf.Vec3f(0.76, 0.82, 0.95))

    def camera(path: str, position: tuple[float, float, float]) -> str:
        camera_prim = UsdGeom.Camera.Define(stage, path)
        camera_prim.CreateFocalLengthAttr(48.0)
        camera_prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        transform = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*position), Gf.Vec3d(0.0, 0.0, 1.05), Gf.Vec3d(0.0, 0.0, 1.0)
        ).GetInverse()
        UsdGeom.Xformable(camera_prim.GetPrim()).AddTransformOp().Set(transform)
        return path

    return camera("/World/FrontCamera", (1.35, -0.25, 1.10)), camera(
        "/World/BackCamera", (-1.35, 0.25, 1.10)
    )


def capture(camera_path: str, output: Path, resolution: tuple[int, int]) -> None:
    import omni.replicator.core as rep

    output.mkdir(parents=True, exist_ok=True)
    product = rep.create.render_product(camera_path, resolution)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=str(output), rgb=True)
    writer.attach([product])
    rep.orchestrator.step(rt_subframes=8)
    writer.detach()


def synthetic_vest_values(
    nodes,
    surface_mesh,
    bindings,
    center,
    radius: float,
    proximity_range: float = 0.060,
):
    import numpy as np

    from gear_sonic.cloth_demo.geometry import interpolate_overlay_positions_normals

    centers, _ = interpolate_overlay_positions_normals(nodes, surface_mesh, bindings)
    clearance = np.linalg.norm(centers - np.asarray(center), axis=1) - radius
    mapped = np.clip(
        (proximity_range - clearance) / proximity_range * 64.0, 0.0, 64.0
    )
    values = np.zeros(256, dtype=np.float32)
    values[bindings.channels - 1] = mapped
    return values, float(clearance.min())


def run(simulation_app) -> bool:
    import carb
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import DeformablePrim, RigidPrim
    from pxr import PhysxSchema, UsdGeom

    from gear_sonic.cloth_demo.geometry import (
        build_open_vest_mesh,
        build_vest_taxel_bindings,
    )
    from gear_sonic.cloth_demo.overlay import TactileOverlay
    from gear_sonic.cloth_demo.physics import (
        ClothPhysicsConfig,
        author_cloth_physics,
        author_kinematic_pad,
        author_torso_collider,
        build_torso_hull,
        point_to_triangle_mesh_distance,
        torso_node_clearance,
    )
    from gear_sonic.tactile_3d.mapping import Calibration

    app_version = str(carb.settings.get_settings().get("/app/version") or "unknown")
    if not ARGS.allow_other_version and not app_version.startswith("6.0.1"):
        raise RuntimeError(
            f"This demo is gated to Isaac Sim 6.0.1, but the app reports {app_version}"
        )

    dt = 1.0 / ARGS.hz
    world = World(
        physics_dt=dt,
        rendering_dt=1.0 / 30.0,
        stage_units_in_meters=1.0,
        backend="numpy",
        device="cuda:0",
    )
    stage = world.stage
    UsdGeom.Xform.Define(stage, "/World")
    physics_context = world.get_physics_context()
    scene_prim = stage.GetPrimAtPath(physics_context.prim_path)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    physx_scene.GetTimeStepsPerSecondAttr().Set(ARGS.hz)
    physx_scene.GetGpuMaxDeformableSurfaceContactsAttr().Set(4 * 1024 * 1024)

    front_camera, back_camera = add_environment(stage)
    surface_mesh = build_open_vest_mesh(z_bottom=0.80)
    bindings = build_vest_taxel_bindings(
        surface_mesh, Calibration.load(ARGS.calibration)
    )
    hull = build_torso_hull()
    config = ClothPhysicsConfig(hz=ARGS.hz)
    author_torso_collider(stage, hull)
    cloth_path = author_cloth_physics(stage, surface_mesh, config)
    pad_radius = 0.045
    pad_path = author_kinematic_pad(stage, radius=pad_radius)
    overlay = TactileOverlay(stage, surface_mesh, bindings)

    cloth = DeformablePrim(cloth_path, deformable_type="surface")
    pad = RigidPrim(pad_path)
    simulation_app.update()
    world.reset()
    if not cloth.is_physics_tensor_entity_valid():
        raise RuntimeError("JuQiao surface deformable did not produce a valid tensor view")
    if not pad.is_physics_tensor_entity_valid():
        raise RuntimeError("Synthetic contact pad did not produce a valid rigid tensor view")

    def read_positions() -> np.ndarray:
        positions, _, _ = cloth.get_nodal_positions()
        return positions.numpy()[0].copy()

    initial = read_positions()
    if initial.shape != surface_mesh.positions.shape:
        raise RuntimeError(
            f"unexpected nodal shape {initial.shape}; expected {surface_mesh.positions.shape}"
        )
    initial_edges = np.unique(
        np.sort(
            np.concatenate(
                (
                    surface_mesh.triangles[:, (0, 1)],
                    surface_mesh.triangles[:, (1, 2)],
                    surface_mesh.triangles[:, (2, 0)],
                )
            ),
            axis=1,
        ),
        axis=0,
    )
    initial_edge_lengths = np.linalg.norm(
        initial[initial_edges[:, 1]] - initial[initial_edges[:, 0]], axis=1
    )
    top = surface_mesh.top_mask
    finite = bool(np.isfinite(initial).all())
    anchor_max_drift = 0.0
    torso_max_node_penetration = 0.0
    maximum_edge_stretch = 1.0
    minimum_edge_stretch = 1.0
    pad_proximity_observed = False
    pad_max_surface_penetration = 0.0
    synthetic_peak_value = 0.0
    final_active_taxels = 0
    memory_before = process_gpu_memory_mb()
    render_stride = max(1, ARGS.hz // 30)

    def step(
        index: int, *, render: bool, pad_active: bool = True, read_pad: bool = False
    ) -> np.ndarray:
        commanded_center = pad_position(index * dt)
        physical_center = commanded_center if pad_active else (0.60, 0.03, 1.08)
        pad.set_world_poses(
            positions=np.asarray([physical_center], dtype=np.float32)
        )
        world.step(render=render)
        if read_pad:
            actual_positions, _ = pad.get_world_poses()
            return actual_positions.numpy()[0].copy()
        return np.asarray(physical_center, dtype=np.float64)

    if ARGS.seconds == 0:
        index = 0
        print(
            f"[juqiao-cloth] app_version={app_version} interactive=True "
            "scope=88/624 torso taxels signal=synthetic proximity",
            flush=True,
        )
        while simulation_app.is_running():
            center = step(index, render=True, read_pad=True)
            positions = read_positions()
            values, _ = synthetic_vest_values(
                positions, surface_mesh, bindings, center, pad_radius
            )
            overlay.update(positions, values)
            index += 1
        return True

    step_count = int(round(ARGS.seconds * ARGS.hz))
    wall_start = time.perf_counter()
    final = initial
    contact_trajectory = np.empty((step_count, *initial.shape), dtype=np.float32)
    contact_centers = np.empty((step_count, 3), dtype=np.float32)
    pad_pose_max_error = 0.0
    for index in range(step_count):
        center = step(index, render=False, read_pad=True)
        pad_pose_max_error = max(
            pad_pose_max_error,
            float(np.linalg.norm(center - np.asarray(pad_position(index * dt)))),
        )
        final = read_positions()
        finite = finite and bool(np.isfinite(final).all())
        if not finite:
            break
        contact_trajectory[index] = final
        contact_centers[index] = center
        anchor_max_drift = max(
            anchor_max_drift,
            float(np.linalg.norm(final[top] - initial[top], axis=1).max()),
        )
        minimum_torso_clearance = float(torso_node_clearance(final, hull).min())
        torso_max_node_penetration = max(
            torso_max_node_penetration, max(0.0, -minimum_torso_clearance)
        )
        edge_lengths = np.linalg.norm(
            final[initial_edges[:, 1]] - final[initial_edges[:, 0]], axis=1
        )
        ratios = edge_lengths / initial_edge_lengths
        maximum_edge_stretch = max(maximum_edge_stretch, float(ratios.max()))
        minimum_edge_stretch = min(minimum_edge_stretch, float(ratios.min()))
        values, pad_clearance = synthetic_vest_values(
            final, surface_mesh, bindings, center, pad_radius
        )
        mapped_values = values[bindings.channels - 1]
        synthetic_peak_value = max(
            synthetic_peak_value, float(mapped_values.max())
        )
        final_active_taxels = int(np.count_nonzero(mapped_values > 0.0))
        pad_proximity_observed = pad_proximity_observed or pad_clearance <= config.contact_offset
        pad_surface_clearance = (
            point_to_triangle_mesh_distance(center, final, surface_mesh.triangles)
            - pad_radius
        )
        pad_max_surface_penetration = max(
            pad_max_surface_penetration, max(0.0, -pad_surface_clearance)
        )
        if index % render_stride == 0 or index == step_count - 1:
            overlay.update(final, values)
            world.render()
    sampled_wall_seconds = time.perf_counter() - wall_start

    if ARGS.screenshot_dir:
        for _ in range(12):
            world.render()
        capture(
            front_camera,
            ARGS.screenshot_dir / "front_with_pad",
            (ARGS.width, ARGS.height),
        )
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/SyntheticContactPad")).MakeInvisible()
        for _ in range(8):
            world.render()
        capture(front_camera, ARGS.screenshot_dir / "front_heat", (ARGS.width, ARGS.height))
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/FrontBackdrop")).MakeInvisible()
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/BackBackdrop")).MakeVisible()
        for _ in range(8):
            world.render()
        capture(back_camera, ARGS.screenshot_dir / "back", (ARGS.width, ARGS.height))

    world.reset()
    baseline_finite = True
    pad_collision_response = 0.0
    response_node = -1
    response_step = -1
    for index in range(step_count):
        step(index, render=False, pad_active=False)
        baseline = read_positions()
        baseline_finite = baseline_finite and bool(np.isfinite(baseline).all())
        if not baseline_finite or not finite:
            break
        sphere_surface_distance = (
            np.linalg.norm(
                contact_trajectory[index] - contact_centers[index], axis=1
            )
            - pad_radius
        )
        nearby = sphere_surface_distance <= 2.0 * config.contact_offset
        if np.any(nearby):
            node_indices = np.flatnonzero(nearby)
            differences = np.linalg.norm(
                contact_trajectory[index, nearby] - baseline[nearby], axis=1
            )
            local_index = int(np.argmax(differences))
            local_response = float(differences[local_index])
            if local_response > pad_collision_response:
                pad_collision_response = local_response
                response_node = int(node_indices[local_index])
                response_step = index

    world.reset()
    physics_wall_start = time.perf_counter()
    for index in range(step_count):
        step(index, render=False)
    physics_wall_seconds = time.perf_counter() - physics_wall_start
    physics_final_finite = bool(np.isfinite(read_positions()).all())
    memory_after = process_gpu_memory_mb()

    simulated_seconds = step_count * dt
    anchor_tolerance = 0.001
    penetration_tolerance = config.rest_offset + 0.001
    pad_penetration_tolerance = config.rest_offset + 0.001
    response_threshold = 0.002
    passed = (
        finite
        and baseline_finite
        and physics_final_finite
        and anchor_max_drift <= anchor_tolerance
        and torso_max_node_penetration <= penetration_tolerance
        and minimum_edge_stretch >= 0.35
        and maximum_edge_stretch <= 2.5
        and pad_proximity_observed
        and pad_max_surface_penetration <= pad_penetration_tolerance
        and pad_collision_response >= response_threshold
    )
    print(
        f"[juqiao-cloth] app_version={app_version} nodes={len(initial)} "
        f"triangles={len(surface_mesh.triangles)} fixed_nodes={int(top.sum())}",
        flush=True,
    )
    print(
        "[juqiao-cloth] scope=88/624 torso taxels "
        "signal=synthetic geometric proximity (not measured force)",
        flush=True,
    )
    print(
        f"[juqiao-cloth] simulated_s={simulated_seconds:.3f} "
        f"sampled_wall_s={sampled_wall_seconds:.3f} "
        f"sampled_realtime_factor={simulated_seconds / sampled_wall_seconds:.3f}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] physics_only_wall_s={physics_wall_seconds:.3f} "
        f"physics_only_realtime_factor={simulated_seconds / physics_wall_seconds:.3f} "
        f"physics_final_finite={physics_final_finite}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] anchor_max_drift_m={anchor_max_drift:.6f} "
        f"anchor_tolerance_m={anchor_tolerance:.6f} "
        f"torso_max_node_penetration_m={torso_max_node_penetration:.6f} "
        f"node_tolerance_m={penetration_tolerance:.6f}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] edge_stretch_range={minimum_edge_stretch:.3f}.."
        f"{maximum_edge_stretch:.3f} pad_proximity_observed={pad_proximity_observed}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] pad_max_surface_penetration_m="
        f"{pad_max_surface_penetration:.6f} "
        f"pad_penetration_tolerance_m={pad_penetration_tolerance:.6f} "
        f"local_collision_response_vs_far_pad_m={pad_collision_response:.6f} "
        f"response_threshold_m={response_threshold:.6f} "
        f"response_node={response_node} "
        f"response_time_s={response_step * dt:.3f} "
        f"baseline_finite={baseline_finite}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] synthetic_peak_raw={synthetic_peak_value:.3f} "
        f"final_active_taxels={final_active_taxels}/88 "
        f"pad_pose_max_error_m={pad_pose_max_error:.9f}",
        flush=True,
    )
    print(
        f"[juqiao-cloth] gpu_process_memory_mb_before={memory_before} "
        f"gpu_process_memory_mb_after={memory_after}",
        flush=True,
    )
    print(f"[juqiao-cloth] RESULT={'PASS' if passed else 'FAIL'}", flush=True)
    return passed


def main() -> int:
    simulation_app = None
    exit_code = 1
    try:
        from isaacsim import SimulationApp

        simulation_app = SimulationApp(
            {
                "headless": ARGS.headless,
                "width": ARGS.width,
                "height": ARGS.height,
                "multi_gpu": False,
                "renderer": "RaytracedLighting",
                "extra_args": simulation_app_extra_args(),
            }
        )
        exit_code = 0 if run(simulation_app) else 2
    except Exception:
        print("[juqiao-cloth] RESULT=ERROR", flush=True)
        traceback.print_exc()
    finally:
        status_path = os.environ.get("JUQIAO_STATUS_FILE")
        if status_path:
            Path(status_path).write_text(f"{exit_code}\n", encoding="utf-8")
        if simulation_app is not None:
            simulation_app.close()
    return exit_code


raise SystemExit(main())
