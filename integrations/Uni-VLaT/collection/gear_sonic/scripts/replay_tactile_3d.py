#!/usr/bin/env python3
"""Replay G1 state and all three tactile streams together in Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gear_sonic.tactile_3d.catalog import CONVERSION_VERSION, catalog_fingerprint
from gear_sonic.tactile_3d.episode import Episode
from gear_sonic.tactile_3d.heat_style import HeatStyle
from gear_sonic.tactile_3d.mapping import Calibration


_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class CatalogEpisode:
    episode_index: int
    frames: int
    fps: float
    duration: float
    task: str
    npz: Path
    source_sha256: str
    npz_sha256: str


@dataclass(frozen=True)
class CatalogDataset:
    name: str
    task: str
    total_frames: int
    joint_names_sha256: str
    episodes: tuple[CatalogEpisode, ...]


@dataclass(frozen=True)
class ReplayCatalog:
    path: Path
    source_digest: str
    cache_root: Path
    datasets: tuple[CatalogDataset, ...]


@dataclass(frozen=True)
class CatalogSelection:
    dataset_position: int
    episode_position: int


@dataclass
class BrowserState:
    """Pure selection state; Isaac/UI callbacks only enqueue navigation commands."""

    catalog: ReplayCatalog
    active: CatalogSelection
    pending: CatalogSelection | None = None
    pending_autoplay: bool = False
    status: str = "Ready"

    @property
    def dataset(self) -> CatalogDataset:
        return self.catalog.datasets[self.active.dataset_position]

    @property
    def episode(self) -> CatalogEpisode:
        return self.dataset.episodes[self.active.episode_position]

    def request_dataset(self, delta: int) -> bool:
        if self.pending is not None:
            return False
        target = self.active.dataset_position + int(delta)
        if not 0 <= target < len(self.catalog.datasets):
            return False
        self.pending = CatalogSelection(target, 0)
        self.pending_autoplay = False
        self.status = f"Loading dataset {self.catalog.datasets[target].name}..."
        return True

    def request_episode(self, delta: int, *, autoplay: bool = False) -> bool:
        if self.pending is not None:
            return False
        target = self.active.episode_position + int(delta)
        if not 0 <= target < len(self.dataset.episodes):
            return False
        self.pending = CatalogSelection(self.active.dataset_position, target)
        self.pending_autoplay = bool(autoplay)
        episode = self.dataset.episodes[target]
        self.status = f"Loading episode {episode.episode_index}..."
        return True

    def commit_pending(self) -> bool:
        if self.pending is None:
            raise RuntimeError("no pending catalog selection")
        autoplay = self.pending_autoplay
        self.active = self.pending
        self.pending = None
        self.pending_autoplay = False
        self.status = "Ready"
        return autoplay

    def fail_pending(self, error: Exception | str) -> None:
        self.pending = None
        self.pending_autoplay = False
        self.status = f"Load failed: {error}"


def _catalog_path(value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"catalog {field} must be a non-empty path string")
    return Path(value)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def load_catalog(path: str | Path) -> ReplayCatalog:
    """Parse and validate the read-only v1 browser catalog without Isaac imports."""
    catalog_path = Path(path).expanduser().resolve()
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("catalog root must be an object")
    if raw.get("version") != 1:
        raise ValueError("catalog version must be 1")
    if raw.get("readonly") is not True:
        raise ValueError("catalog must explicitly declare readonly=true")
    source_digest = raw.get("source_digest")
    if not isinstance(source_digest, str) or _SHA256_RE.fullmatch(source_digest) is None:
        raise ValueError("catalog source_digest must be a SHA-256 hex digest")

    cache_root = _catalog_path(raw.get("cache_root"), field="cache_root").expanduser()
    if not cache_root.is_absolute():
        cache_root = catalog_path.parent / cache_root
    cache_root = cache_root.resolve()

    raw_datasets = raw.get("datasets")
    if not isinstance(raw_datasets, list) or not raw_datasets:
        raise ValueError("catalog datasets must be a non-empty list")
    try:
        computed_digest = catalog_fingerprint(raw_datasets)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("catalog fingerprint inputs are invalid") from error
    if not hmac.compare_digest(source_digest.lower(), computed_digest):
        raise ValueError(
            "catalog source_digest does not match the catalog dataset fingerprint"
        )
    datasets: list[CatalogDataset] = []
    names: set[str] = set()
    for raw_dataset in raw_datasets:
        if not isinstance(raw_dataset, dict):
            raise ValueError("each catalog dataset must be an object")
        name = raw_dataset.get("name")
        task = raw_dataset.get("task")
        total_frames = raw_dataset.get("total_frames")
        joint_names_sha256 = raw_dataset.get("joint_names_sha256")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("catalog dataset names must be non-empty and unique")
        if not isinstance(task, str):
            raise ValueError(f"dataset {name}: task must be a string")
        if (
            not isinstance(joint_names_sha256, str)
            or _SHA256_RE.fullmatch(joint_names_sha256) is None
        ):
            raise ValueError(f"dataset {name}: invalid joint_names_sha256")
        if (
            not isinstance(total_frames, int)
            or isinstance(total_frames, bool)
            or total_frames <= 0
        ):
            raise ValueError(f"dataset {name}: total_frames must be positive")
        raw_episodes = raw_dataset.get("episodes")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            raise ValueError(f"dataset {name}: episodes must be a non-empty list")

        episodes: list[CatalogEpisode] = []
        episode_indices: set[int] = set()
        for raw_episode in raw_episodes:
            if not isinstance(raw_episode, dict):
                raise ValueError(f"dataset {name}: each episode must be an object")
            episode_index = raw_episode.get("episode_index")
            frames = raw_episode.get("frames")
            fps = raw_episode.get("fps")
            duration = raw_episode.get("duration")
            episode_task = raw_episode.get("task")
            source_sha256 = raw_episode.get("source_sha256")
            npz_sha256 = raw_episode.get("npz_sha256")
            if (
                not isinstance(episode_index, int)
                or isinstance(episode_index, bool)
                or episode_index < 0
                or episode_index in episode_indices
            ):
                raise ValueError(
                    f"dataset {name}: episode indices must be unique non-negative ints"
                )
            if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
                raise ValueError(f"dataset {name} episode {episode_index}: frames must be positive")
            if (
                not isinstance(fps, (int, float))
                or isinstance(fps, bool)
                or not math.isfinite(float(fps))
                or float(fps) <= 0
            ):
                raise ValueError(f"dataset {name} episode {episode_index}: fps must be positive")
            if (
                not isinstance(duration, (int, float))
                or isinstance(duration, bool)
                or not math.isfinite(float(duration))
                or float(duration) < 0
            ):
                raise ValueError(
                    f"dataset {name} episode {episode_index}: duration must be finite"
                )
            if not math.isclose(
                float(duration), frames / float(fps), rel_tol=1e-6, abs_tol=1e-6
            ):
                raise ValueError(
                    f"dataset {name} episode {episode_index}: "
                    "duration does not match frames/fps"
                )
            if not isinstance(episode_task, str):
                raise ValueError(f"dataset {name} episode {episode_index}: task must be a string")
            if not isinstance(source_sha256, str) or _SHA256_RE.fullmatch(source_sha256) is None:
                raise ValueError(f"dataset {name} episode {episode_index}: invalid source_sha256")
            if not isinstance(npz_sha256, str) or _SHA256_RE.fullmatch(npz_sha256) is None:
                raise ValueError(f"dataset {name} episode {episode_index}: invalid npz_sha256")

            npz = _catalog_path(raw_episode.get("npz"), field="episode npz").expanduser()
            if not npz.is_absolute():
                npz = cache_root / npz
            npz = Path(os.path.abspath(npz))
            if not _inside(npz, cache_root):
                raise ValueError(
                    f"dataset {name} episode {episode_index}: npz escapes cache_root"
                )
            try:
                resolved_npz = npz.resolve(strict=False)
            except RuntimeError as error:
                raise ValueError(
                    f"dataset {name} episode {episode_index}: npz cannot be resolved"
                ) from error
            if not _inside(resolved_npz, cache_root):
                raise ValueError(
                    f"dataset {name} episode {episode_index}: npz symlink escapes cache_root"
                )
            episodes.append(
                CatalogEpisode(
                    episode_index=episode_index,
                    frames=frames,
                    fps=float(fps),
                    duration=float(duration),
                    task=episode_task,
                    npz=npz,
                    source_sha256=source_sha256.lower(),
                    npz_sha256=npz_sha256.lower(),
                )
            )
            episode_indices.add(episode_index)

        episodes.sort(key=lambda episode: episode.episode_index)
        if sum(episode.frames for episode in episodes) != total_frames:
            raise ValueError(f"dataset {name}: total_frames does not match episode metadata")
        datasets.append(
            CatalogDataset(
                name=name,
                task=task,
                total_frames=total_frames,
                joint_names_sha256=joint_names_sha256.lower(),
                episodes=tuple(episodes),
            )
        )
        names.add(name)
    return ReplayCatalog(catalog_path, source_digest.lower(), cache_root, tuple(datasets))


def initial_selection(
    catalog: ReplayCatalog,
    dataset_name: str | None = None,
    episode_index: int | None = None,
) -> CatalogSelection:
    dataset_position = 0
    if dataset_name is not None:
        matches = [
            i
            for i, dataset in enumerate(catalog.datasets)
            if dataset.name == dataset_name
        ]
        if not matches:
            raise ValueError(f"dataset not found in catalog: {dataset_name}")
        dataset_position = matches[0]
    episodes = catalog.datasets[dataset_position].episodes
    episode_position = 0
    if episode_index is not None:
        matches = [
            i
            for i, episode in enumerate(episodes)
            if episode.episode_index == episode_index
        ]
        if not matches:
            raise ValueError(
                f"episode {episode_index} not found in dataset "
                f"{catalog.datasets[dataset_position].name}"
            )
        episode_position = matches[0]
    return CatalogSelection(dataset_position, episode_position)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_npz", type=Path, nargs="?")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--auto-next", action="store_true")
    parser.add_argument(
        "--catalog-smoke",
        action="store_true",
        help="headless: load the first episode of every dataset, then exit",
    )
    parser.add_argument("--robot-usd", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--external-view-dir",
        type=Path,
        help="publish an interactive headless RGB view through frames.mmap/commands.sock",
    )
    parser.add_argument(
        "--external-view-fps",
        type=float,
        default=25.0,
        help="maximum external RGB publication rate (default: 25)",
    )
    parser.add_argument("--render-frame", type=int, default=-1)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument(
        "--cycles",
        type=int,
        default=0,
        help="Exit after this many complete playback cycles",
    )
    parser.add_argument("--view", choices=("front", "back"), default="front")
    parser.add_argument(
        "--shot", choices=("garment", "detail", "full"), default="detail"
    )
    parser.add_argument(
        "--scale",
        choices=("fixed", "frame", "episode"),
        default="fixed",
        help="fixed is comparable across sensors; frame/episode are per-sensor debug scales",
    )
    parser.add_argument(
        "--noise-floor",
        type=float,
        default=0.0,
        help="hide raw values at or below this calibrated noise floor",
    )
    parser.add_argument(
        "--heat-saturation",
        type=float,
        default=64.0,
        help="raw value rendered as maximum heat in fixed scale",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument(
        "--anti-aliasing",
        type=int,
        choices=range(5),
        default=4,
        metavar="{0,1,2,3,4}",
        help="Isaac anti-aliasing mode; 4=RTXAA preserves fabric detail",
    )
    parser.add_argument(
        "--robot-only",
        action="store_true",
        help="Render the untouched repository G1 without garment/head overlays",
    )
    parser.add_argument(
        "--neutral-pose",
        action="store_true",
        help="Use zero joint positions for geometry validation",
    )
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.noise_floor)
        or not math.isfinite(args.heat_saturation)
        or args.noise_floor < 0
        or args.heat_saturation <= args.noise_floor
    ):
        parser.error("heat saturation must be greater than a non-negative noise floor")
    if (args.episode_npz is None) == (args.catalog is None):
        parser.error("provide exactly one of EPISODE_NPZ or --catalog")
    if args.catalog is None and any(
        value is not None for value in (args.dataset, args.episode)
    ):
        parser.error("--dataset and --episode require --catalog")
    if args.catalog is None and (args.auto_next or args.catalog_smoke):
        parser.error("--auto-next and --catalog-smoke require --catalog")
    if args.auto_next and args.loop:
        parser.error("--auto-next and --loop are mutually exclusive")
    if args.auto_next and args.cycles > 0:
        parser.error("--auto-next and --cycles are mutually exclusive")
    if not math.isfinite(args.external_view_fps) or args.external_view_fps <= 0:
        parser.error("--external-view-fps must be finite and positive")
    if args.catalog_smoke:
        if args.dataset is not None or args.episode is not None:
            parser.error("--catalog-smoke always checks each dataset's first episode")
        args.headless = True
    if args.external_view_dir is not None:
        args.headless = True
    return args


FOOT_LINK_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_CONTACT_POINTS = np.asarray(
    ((-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03),
     (0.12, 0.03, -0.03), (0.12, -0.03, -0.03),
     (0.14, 0.0, -0.028)),
    dtype=np.float32,
)
FOOT_CONTACT_RADIUS = 0.005


def add_environment(stage, view: str) -> None:
    def aim(prim, position: Gf.Vec3d, target: Gf.Vec3d) -> None:
        transform = Gf.Matrix4d().SetLookAt(
            position, target, Gf.Vec3d(0.0, 0.0, 1.0)
        ).GetInverse()
        UsdGeom.Xformable(prim).AddTransformOp().Set(transform)

    floor_material = UsdShade.Material.Define(stage, "/World/Looks/Floor")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Floor/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.075, 0.085, 0.105))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.78)
    floor_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    floor = UsdGeom.Cube.Define(stage, "/World/StudioFloor")
    floor.CreateSizeAttr(2.0)
    xf = UsdGeom.Xformable(floor.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.055))
    xf.AddScaleOp().Set(Gf.Vec3f(2.5, 2.5, 0.05))
    UsdShade.MaterialBindingAPI(floor.GetPrim()).Bind(floor_material)

    backdrop_material = UsdShade.Material.Define(stage, "/World/Looks/Backdrop")
    backdrop_shader = UsdShade.Shader.Define(stage, "/World/Looks/Backdrop/PreviewSurface")
    backdrop_shader.CreateIdAttr("UsdPreviewSurface")
    backdrop_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.115, 0.135, 0.170))
    backdrop_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.96)
    backdrop_material.CreateSurfaceOutput().ConnectToSource(backdrop_shader.ConnectableAPI(), "surface")
    backdrop = UsdGeom.Cube.Define(stage, "/World/StudioBackdrop")
    backdrop.CreateSizeAttr(2.0)
    backdrop_xf = UsdGeom.Xformable(backdrop.GetPrim())
    backdrop_xf.AddTranslateOp().Set(Gf.Vec3d(-1.15 if view == "front" else 1.15, 0.0, 1.45))
    backdrop_xf.AddScaleOp().Set(Gf.Vec3f(0.04, 2.6, 1.55))
    UsdShade.MaterialBindingAPI(backdrop.GetPrim()).Bind(backdrop_material)

    key = UsdLux.DiskLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(3900.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.91, 0.82))
    key.CreateRadiusAttr(0.72)
    key_x = 1.8 if view == "front" else -1.8
    aim(
        key.GetPrim(),
        Gf.Vec3d(key_x, -1.45, 2.35),
        Gf.Vec3d(0.0, 0.0, 1.18),
    )
    fill = UsdLux.DiskLight.Define(stage, "/World/FillLight")
    fill.CreateIntensityAttr(1250.0)
    fill.CreateColorAttr(Gf.Vec3f(0.60, 0.76, 1.0))
    fill.CreateRadiusAttr(0.82)
    fill_x = 0.7 if view == "front" else -0.7
    aim(
        fill.GetPrim(),
        Gf.Vec3d(fill_x, 1.55, 1.72),
        Gf.Vec3d(0.0, 0.0, 1.12),
    )
    dome = UsdLux.DomeLight.Define(stage, "/World/StudioDome")
    dome.CreateIntensityAttr(430.0)
    dome.CreateColorAttr(Gf.Vec3f(0.78, 0.84, 0.95))
    hdri = Path(__file__).resolve().parents[1] / "tactile_3d" / "assets" / "HDRI" / "studio_small_08_1k.hdr"
    if hdri.exists():
        dome.CreateTextureFileAttr(Sdf.AssetPath(hdri.as_posix()))
        dome.CreateTextureFormatAttr("latlong")
    graze = UsdLux.DiskLight.Define(stage, "/World/FabricGrazeLight")
    graze.CreateIntensityAttr(1200.0)
    graze.CreateColorAttr(Gf.Vec3f(0.72, 0.82, 1.0))
    graze.CreateRadiusAttr(0.20)
    graze_x = 0.35 if view == "front" else -0.35
    aim(
        graze.GetPrim(),
        Gf.Vec3d(graze_x, -1.35, 1.30),
        Gf.Vec3d(0.0, 0.0, 1.10),
    )
    rim = UsdLux.SphereLight.Define(stage, "/World/HeadRimLight")
    rim.CreateIntensityAttr(1350.0)
    rim.CreateColorAttr(Gf.Vec3f(0.58, 0.74, 1.0))
    rim.CreateRadiusAttr(0.24)
    UsdGeom.Xformable(rim.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-0.25, 0.10, 2.25))


def style_robot(stage) -> None:
    def preview_material(name: str, color: tuple[float, float, float], roughness: float, metallic: float):
        material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    robot_shell = preview_material("RobotShellMatte", (0.34, 0.37, 0.41), 0.52, 0.10)
    dark_shell = preview_material("RobotDarkMatte", (0.026, 0.031, 0.040), 0.42, 0.06)
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Xform":
            continue
        name = prim.GetName().lower()
        material = None
        if name == "head_link" or "hand_" in name or "rubber_hand" in name or "wrist_" in name or "foot" in name:
            material = dark_shell
        elif any(token in name for token in ("hip_", "knee_", "ankle_", "pelvis")):
            material = robot_shell
        if material is not None:
            UsdShade.MaterialBindingAPI(prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )


def set_camera(stage, width: int, height: int, view: str, shot: str) -> Sdf.Path:
    front = view == "front"
    if shot == "garment":
        distance, lateral, camera_z, target_z = 2.15, 0.45, 1.22, 1.15
    elif shot == "detail":
        distance, lateral, camera_z, target_z = 3.05, 0.42, 1.03, 0.77
    else:
        # The 50 mm camera needs this distance to contain the complete G1 with
        # margin at 4:3, including tilted and single-support replay frames.
        distance, lateral, camera_z, target_z = 5.35, 0.55, 1.05, 0.68
    position = Gf.Vec3d(
        distance if front else -distance,
        -lateral if front else lateral,
        camera_z,
    )
    camera = UsdGeom.Camera.Define(stage, "/World/G1TactileRenderCamera")
    camera.CreateFocalLengthAttr(50.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    transform = Gf.Matrix4d().SetLookAt(
        position, Gf.Vec3d(0.0, 0.0, target_z), Gf.Vec3d(0.0, 0.0, 1.0)
    ).GetInverse()
    UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(transform)
    return camera.GetPath()


def align_initial_heading(orientations: np.ndarray, init_base_quat: np.ndarray) -> np.ndarray:
    """Preserve recorded tilt/turning after removing the initial world heading."""
    result = orientations / np.linalg.norm(orientations, axis=1, keepdims=True)
    w, x, y, z = init_base_quat / np.linalg.norm(init_base_quat)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = np.cos(-0.5 * yaw), np.sin(-0.5 * yaw)
    rw, rx, ry, rz = result.T
    return np.stack(
        (c * rw - s * rz, c * rx - s * ry,
         c * ry + s * rx, c * rz + s * rw),
        axis=1,
    ).astype(np.float32)


class ReplayWindow:
    """Thin Isaac UI: callbacks enqueue commands and never load an Episode."""

    def __init__(
        self,
        episode: Episode,
        commands: list[tuple[str, int | None]],
        scale: str,
        heat_style: HeatStyle,
        browser: BrowserState | None,
    ) -> None:
        import omni.ui as ui

        self._commands = commands
        self._setting_slider = False
        height = 530 if browser is not None else 360
        self.window = ui.Window("G1 Tactile Replay", width=500, height=height)
        self.window.deferred_dock_in("Content", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
        self.window.set_visibility_changed_fn(self._visibility_changed)
        with self.window.frame:
            with ui.VStack(spacing=4, height=0):
                ui.Label("G1 3D Tactile Replay", height=28, style={"font_size": 20})
                if browser is not None:
                    ui.Label(
                        "READ-ONLY DATASET BROWSER",
                        style={"color": 0xFF55CCFF, "font_size": 16},
                    )
                    self.source_label = ui.Label(
                        f"Source digest: {browser.catalog.source_digest}",
                        word_wrap=True,
                    )
                    with ui.HStack(height=32, spacing=6):
                        self.previous_dataset = ui.Button(
                            "< Dataset", clicked_fn=lambda: self._submit("dataset", -1)
                        )
                        self.dataset_label = ui.Label("")
                        self.next_dataset = ui.Button(
                            "Dataset >", clicked_fn=lambda: self._submit("dataset", 1)
                        )
                    with ui.HStack(height=32, spacing=6):
                        self.previous_episode = ui.Button(
                            "< Episode", clicked_fn=lambda: self._submit("episode", -1)
                        )
                        self.episode_label = ui.Label("")
                        self.next_episode = ui.Button(
                            "Episode >", clicked_fn=lambda: self._submit("episode", 1)
                        )
                    self.task_label = ui.Label("", word_wrap=True)
                    self.frames_label = ui.Label("")
                    self.status_label = ui.Label("", style={"color": 0xFF70D8FF})
                else:
                    self.source_label = None
                    self.previous_dataset = None
                    self.dataset_label = None
                    self.next_dataset = None
                    self.previous_episode = None
                    self.episode_label = None
                    self.next_episode = None
                    self.task_label = None
                    self.frames_label = None
                    self.status_label = None

                self.frame_label = ui.Label("Frame 1 / 1")
                self.maxima_label = ui.Label("Vest 0  |  Left 0  |  Right 0")
                self.active_label = ui.Label(
                    f"Active (>{heat_style.noise_floor:g}): Vest 0  |  Left 0  |  Right 0"
                )
                self.slider = ui.IntSlider(min=0, max=max(episode.frame_count - 1, 0))
                self._slider_callback = self.slider.model.add_value_changed_fn(
                    self._seek
                )
                with ui.HStack(height=34, spacing=6):
                    ui.Button(
                        "Play / Pause", clicked_fn=lambda: self._submit("play_pause")
                    )
                    ui.Button("-1", clicked_fn=lambda: self._submit("frame", -1))
                    ui.Button("+1", clicked_fn=lambda: self._submit("frame", 1))
                    ui.Button("Restart", clicked_fn=lambda: self._submit("restart"))
                ui.Label(
                    "Mapping audit: select a heat tile in Stage to inspect "
                    "device/channel/row/col.",
                    word_wrap=True,
                )
                scale_text = {
                    "fixed": (
                        "fixed across sensors; yellow saturates at raw "
                        f"{heat_style.saturation:g}"
                    ),
                    "frame": "debug: normalized per sensor in the current frame",
                    "episode": "debug: normalized per sensor over the episode",
                }[scale]
                ui.Label(
                    f"Heat: raw <= {heat_style.noise_floor:g} hidden | purple low | "
                    f"red/orange medium | yellow high; {scale_text}.",
                    word_wrap=True,
                    style={"color": 0xFF70D8FF},
                )
                ui.Label(
                    "Sleeve seam/proximal orientation is configurable and not yet "
                    "physically calibrated.",
                    word_wrap=True,
                    style={"color": 0xFF55CCFF},
                )
        if browser is not None:
            self.sync_browser(browser)

    def _submit(self, command: str, value: int | None = None) -> None:
        self._commands.append((command, value))

    def _seek(self, model) -> None:
        if not self._setting_slider:
            self._submit("seek", int(model.as_int))

    def _visibility_changed(self, visible: bool) -> None:
        if not visible:
            self._submit("quit")

    def sync_browser(self, browser: BrowserState) -> None:
        if self.dataset_label is None:
            return
        dataset = browser.dataset
        episode = browser.episode
        self.dataset_label.text = (
            f"{dataset.name}  "
            f"({browser.active.dataset_position + 1}/{len(browser.catalog.datasets)})"
        )
        self.episode_label.text = (
            f"#{episode.episode_index}  "
            f"({browser.active.episode_position + 1}/{len(dataset.episodes)})"
        )
        self.task_label.text = f"Task: {episode.task or dataset.task}"
        self.frames_label.text = (
            f"Frames: {episode.frames}  |  {episode.fps:g} Hz  |  "
            f"{episode.duration:.2f} s"
        )
        self.status_label.text = browser.status
        enabled = browser.pending is None
        self.previous_dataset.enabled = enabled and browser.active.dataset_position > 0
        self.next_dataset.enabled = (
            enabled
            and browser.active.dataset_position + 1 < len(browser.catalog.datasets)
        )
        self.previous_episode.enabled = enabled and browser.active.episode_position > 0
        self.next_episode.enabled = (
            enabled and browser.active.episode_position + 1 < len(dataset.episodes)
        )

    def set_episode(self, episode: Episode) -> None:
        self._setting_slider = True
        try:
            self.slider.max = max(episode.frame_count - 1, 0)
            self.slider.model.set_value(0)
        finally:
            self._setting_slider = False

    def set_frame(self, index: int) -> None:
        if int(self.slider.model.as_int) == index:
            return
        self._setting_slider = True
        try:
            self.slider.model.set_value(index)
        finally:
            self._setting_slider = False

    def close(self) -> None:
        self.slider.model.remove_value_changed_fn(self._slider_callback)
        self.window.set_visibility_changed_fn(None)


def capture(camera, output: Path, width: int, height: int) -> None:
    import omni.replicator.core as rep

    product = rep.create.render_product(camera, (width, height))
    writer = rep.WriterRegistry.get("BasicWriter")
    output.mkdir(parents=True, exist_ok=True)
    writer.initialize(output_dir=str(output), rgb=True)
    writer.attach([product])
    rep.orchestrator.step(rt_subframes=8)
    writer.detach()


def ground_base(world: World, robot: SingleArticulation, position: np.ndarray, orientation: np.ndarray) -> None:
    """Recover the unrecorded base height from the lower foot's contact points."""
    robot.set_world_pose(position=position, orientation=orientation)
    world.physics_sim_view.update_articulations_kinematic()
    transforms = np.asarray(
        robot._articulation_view._physics_view.get_link_transforms()
    ).reshape(-1, robot.num_bodies, 7)[0]

    lowest_z = float("inf")
    for name in FOOT_LINK_NAMES:
        x, y, z, qx, qy, qz, qw = transforms[robot._articulation_view.get_link_index(name)]
        world_z_axis = np.asarray(
            (2 * (qx * qz - qy * qw),
             2 * (qy * qz + qx * qw),
             1 - 2 * (qx * qx + qy * qy)),
            dtype=np.float32,
        )
        sole_z = z + float(np.min(FOOT_CONTACT_POINTS @ world_z_axis)) - FOOT_CONTACT_RADIUS
        lowest_z = min(lowest_z, sole_z)

    grounded_position = position.copy()
    grounded_position[2] -= lowest_z
    robot.set_world_pose(position=grounded_position, orientation=orientation)


@dataclass(frozen=True)
class EpisodeRuntime:
    episode: Episode
    base_orientations: np.ndarray
    source_indices: tuple[int, ...]
    episode_scales: dict[str, int] | None
    period: float


def catalog_episode(catalog: ReplayCatalog, selection: CatalogSelection) -> CatalogEpisode:
    return catalog.datasets[selection.dataset_position].episodes[selection.episode_position]


def validate_episode(episode: Episode) -> None:
    if episode.frame_count <= 0:
        raise ValueError("episode contains no frames")
    if not math.isfinite(episode.fps) or episode.fps <= 0:
        raise ValueError("episode fps must be finite and positive")
    if episode.timestamps.shape != (episode.frame_count,):
        raise ValueError("episode timestamps must have one value per frame")
    arrays = (episode.state, episode.root_orientation, episode.init_base_quat, episode.timestamps)
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("episode pose and timestamp arrays must be finite")
    if np.any(np.linalg.norm(episode.root_orientation, axis=1) <= 1e-8):
        raise ValueError("episode contains a zero root quaternion")
    if np.linalg.norm(episode.init_base_quat) <= 1e-8:
        raise ValueError("episode contains a zero initial quaternion")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _open_cache_file_no_follow(cache_root: Path, path: Path) -> int:
    """Open one cache file beneath cache_root without following any symlink."""
    try:
        relative = path.relative_to(cache_root)
    except ValueError as error:
        raise ValueError(f"cached episode escapes cache_root: {path}") from error
    if not relative.parts or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"cached episode has an unsafe relative path: {relative}")

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    if not no_follow:
        raise RuntimeError("this platform does not support O_NOFOLLOW")
    close_on_exec = getattr(os, "O_CLOEXEC", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    directory_flags = os.O_RDONLY | close_on_exec | directory | no_follow
    descriptors = [os.open(cache_root, directory_flags)]
    try:
        for component in relative.parts[:-1]:
            descriptors.append(
                os.open(component, directory_flags, dir_fd=descriptors[-1])
            )
        return os.open(
            relative.parts[-1],
            os.O_RDONLY | close_on_exec | no_follow,
            dir_fd=descriptors[-1],
        )
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _stream_sha256(stream) -> str:
    digest = hashlib.sha256()
    stream.seek(0)
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _stable_file_signature(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def load_catalog_episode(
    catalog: ReplayCatalog, selection: CatalogSelection
) -> Episode:
    dataset = catalog.datasets[selection.dataset_position]
    metadata = catalog_episode(catalog, selection)
    try:
        descriptor = _open_cache_file_no_follow(catalog.cache_root, metadata.npz)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"cached episode NPZ not found: {metadata.npz}"
        ) from error
    except OSError as error:
        raise ValueError(
            f"cannot safely open cached episode NPZ {metadata.npz}: {error.strerror}"
        ) from error

    with os.fdopen(descriptor, "rb", closefd=True) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"cached episode is not a regular file: {metadata.npz}")
        npz_sha256 = _stream_sha256(stream)
        if not hmac.compare_digest(npz_sha256, metadata.npz_sha256):
            raise ValueError(
                "catalog/NPZ file digest mismatch: "
                f"{metadata.npz_sha256} != {npz_sha256}"
            )

        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            required = {
                "state",
                "root_orientation",
                "init_base_quat",
                "vest",
                "left_arm",
                "right_arm",
                "joint_names",
                "fps",
                "timestamps",
                "episode_index",
                "source_sha256",
                "conversion_version",
            }
            missing = sorted(required.difference(data.files))
            if missing:
                raise ValueError(
                    f"cached episode is missing required arrays: {', '.join(missing)}"
                )
            state = np.asarray(data["state"])
            root_orientation = np.asarray(data["root_orientation"])
            init_base_quat = np.asarray(data["init_base_quat"])
            vest = np.asarray(data["vest"])
            left_arm = np.asarray(data["left_arm"])
            right_arm = np.asarray(data["right_arm"])
            joint_names = np.asarray(data["joint_names"])
            fps = np.asarray(data["fps"])
            timestamps = np.asarray(data["timestamps"])
            cached_index_array = np.asarray(data["episode_index"])
            cached_source_array = np.asarray(data["source_sha256"])
            cached_conversion_array = np.asarray(data["conversion_version"])

            if state.shape != (metadata.frames, 43) or state.dtype != np.float32:
                raise ValueError("cached state must be a float32 [frames, 43] array")
            if (
                root_orientation.shape != (metadata.frames, 4)
                or root_orientation.dtype != np.float32
            ):
                raise ValueError(
                    "cached root_orientation must be a float32 [frames, 4] array"
                )
            if init_base_quat.shape != (4,) or init_base_quat.dtype != np.float32:
                raise ValueError("cached init_base_quat must be a float32 [4] array")
            for name, values in (
                ("vest", vest),
                ("left_arm", left_arm),
                ("right_arm", right_arm),
            ):
                if values.shape != (metadata.frames, 256) or values.dtype != np.uint8:
                    raise ValueError(
                        f"cached {name} must be a uint8 [frames, 256] array"
                    )
            if joint_names.shape != (43,) or joint_names.dtype.kind not in "US":
                raise ValueError("cached joint_names must be a string [43] array")
            if fps.shape != (1,) or fps.dtype != np.float32:
                raise ValueError("cached fps must be a float32 [1] array")
            if timestamps.shape != (metadata.frames,) or timestamps.dtype != np.float64:
                raise ValueError("cached timestamps must be a float64 [frames] array")
            if cached_index_array.shape != (1,) or cached_index_array.dtype != np.int64:
                raise ValueError("cached episode_index must be an int64 [1] array")
            if cached_source_array.shape != () or cached_source_array.dtype.kind not in "US":
                raise ValueError("cached source_sha256 must be a string scalar")
            if (
                cached_conversion_array.shape != ()
                or cached_conversion_array.dtype.kind not in "US"
            ):
                raise ValueError("cached conversion_version must be a string scalar")

            joint_name_values = tuple(str(value) for value in joint_names.tolist())
            if (
                any(not name for name in joint_name_values)
                or len(set(joint_name_values)) != len(joint_name_values)
            ):
                raise ValueError("cached joint_names must be non-empty and unique")
            cached_index = int(cached_index_array[0])
            cached_digest = str(cached_source_array.item())
            cached_conversion = str(cached_conversion_array.item())
            episode = Episode(
                state=np.array(state, copy=True),
                root_orientation=np.array(root_orientation, copy=True),
                init_base_quat=np.array(init_base_quat, copy=True),
                vest=np.array(vest, copy=True),
                left_arm=np.array(left_arm, copy=True),
                right_arm=np.array(right_arm, copy=True),
                joint_names=joint_name_values,
                fps=float(fps[0]),
                timestamps=np.array(timestamps, copy=True),
            )
        after = os.fstat(stream.fileno())
        if _stable_file_signature(after) != _stable_file_signature(before):
            raise ValueError(f"cached episode changed while being loaded: {metadata.npz}")

    if cached_index != metadata.episode_index:
        raise ValueError(
            "catalog/NPZ episode index mismatch: "
            f"{metadata.episode_index} != {cached_index}"
        )
    if cached_digest.lower() != metadata.source_sha256:
        raise ValueError(
            "catalog/NPZ source digest mismatch: "
            f"{metadata.source_sha256} != {cached_digest}"
        )
    if cached_conversion != CONVERSION_VERSION:
        raise ValueError(
            "catalog/NPZ conversion version mismatch: "
            f"{CONVERSION_VERSION} != {cached_conversion}"
        )
    joint_names_sha256 = _canonical_sha256(list(episode.joint_names))
    if not hmac.compare_digest(joint_names_sha256, dataset.joint_names_sha256):
        raise ValueError(
            "catalog/NPZ joint_names digest mismatch: "
            f"{dataset.joint_names_sha256} != {joint_names_sha256}"
        )
    validate_episode(episode)
    if episode.frame_count != metadata.frames:
        raise ValueError(
            f"catalog/NPZ frame mismatch: {metadata.frames} != {episode.frame_count}"
        )
    if not math.isclose(episode.fps, metadata.fps, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"catalog/NPZ fps mismatch: {metadata.fps} != {episode.fps}")
    return episode


def prepare_episode_runtime(episode: Episode, robot, scale: str) -> EpisodeRuntime:
    validate_episode(episode)
    base_orientations = align_initial_heading(
        episode.root_orientation, episode.init_base_quat
    )
    if not np.all(np.isfinite(base_orientations)):
        raise ValueError("aligned root orientations are not finite")
    target_by_name = {name: index for index, name in enumerate(episode.joint_names)}
    source_indices = tuple(target_by_name.get(name, -1) for name in robot.dof_names)
    episode_scales = episode.device_vmax if scale == "episode" else None
    return EpisodeRuntime(
        episode=episode,
        base_orientations=base_orientations,
        source_indices=source_indices,
        episode_scales=episode_scales,
        period=1.0 / episode.fps,
    )


def _robot_dof_count(robot) -> int:
    names = tuple(robot.dof_names)
    count = getattr(robot, "num_dof", len(names))
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError("robot num_dof must be an integer")
    if int(count) <= 0:
        raise ValueError("robot num_dof must be positive")
    return int(count)


def require_complete_joint_mapping(runtime: EpisodeRuntime, robot) -> int:
    dof_names = tuple(robot.dof_names)
    robot_dof_count = _robot_dof_count(robot)
    if len(dof_names) != robot_dof_count:
        raise ValueError(
            "robot dof_names length does not match robot num_dof: "
            f"{len(dof_names)} != {robot_dof_count}"
        )
    if len(runtime.source_indices) != robot_dof_count:
        raise ValueError("episode joint mapping width does not match robot DOF count")
    missing = [
        name
        for name, source in zip(dof_names, runtime.source_indices)
        if source < 0
    ]
    mapped = sum(source >= 0 for source in runtime.source_indices)
    if missing or mapped != robot_dof_count:
        raise ValueError(
            "episode is missing robot joints required by replay: "
            + ", ".join(missing)
        )
    return mapped


def map_external_command(command: str, value: object) -> tuple[str, int | None]:
    """Translate the external viewer protocol into the existing replay queue."""
    if command in {"play_pause", "restart", "quit"}:
        if value is not None:
            raise ValueError(f"external {command} command does not accept a value")
        return command, None
    if command in {"frame", "episode", "dataset"}:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) not in (-1, 1)
        ):
            raise ValueError(f"external {command} command requires a -1 or +1 value")
        return command, int(value)
    if command == "seek":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < 0
        ):
            raise ValueError("external seek command requires a non-negative integer value")
        return "seek", int(value)
    raise ValueError(f"unknown external replay command: {command!r}")


def external_frame_metadata(
    runtime: EpisodeRuntime,
    frame_index: int,
    *,
    playing: bool,
    browser: BrowserState | None,
) -> dict[str, object]:
    """Build the stable JSON metadata contract for one published RGB frame."""
    episode = runtime.episode
    if not 0 <= frame_index < episode.frame_count:
        raise IndexError(f"frame index out of range: {frame_index}")
    if browser is None:
        dataset_name = None
        episode_index = None
        task = None
        status = "Ready"
        source_digest = None
        duration = episode.frame_count / episode.fps
    else:
        dataset_name = browser.dataset.name
        episode_index = browser.episode.episode_index
        task = browser.episode.task
        status = browser.status
        source_digest = browser.catalog.source_digest
        duration = browser.episode.duration
    return {
        "dataset": dataset_name,
        "episode": episode_index,
        "task": task,
        "frame": frame_index,
        "frame_count": episode.frame_count,
        "time": float(episode.timestamps[frame_index]),
        "duration": float(duration),
        "playing": bool(playing),
        "status": status,
        "source_digest": source_digest,
    }


def validated_external_rgb(value: object) -> np.ndarray:
    """Reject missing/empty RGB data before it reaches the shared frame file."""
    if value is None:
        raise RuntimeError("external RGB annotator returned no data")
    image = np.asarray(value)
    if image.size == 0:
        raise RuntimeError("external RGB annotator returned an empty frame")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise RuntimeError(
            "external RGB annotator must return uint8 [height, width, 3 or 4]"
        )
    return np.ascontiguousarray(image)


def apply_episode_frame(
    runtime: EpisodeRuntime,
    frame_index: int,
    *,
    world,
    robot,
    garment,
    base_position: np.ndarray,
    scale: str,
    neutral_pose: bool,
) -> dict[str, np.ndarray]:
    positions = np.zeros(len(robot.dof_names), dtype=np.float32)
    if not neutral_pose:
        for destination, source in enumerate(runtime.source_indices):
            if source >= 0:
                positions[destination] = runtime.episode.state[frame_index, source]
    robot.set_joint_positions(positions)
    ground_base(
        world,
        robot,
        base_position,
        runtime.base_orientations[frame_index],
    )
    tactile = runtime.episode.tactile_frame(frame_index)
    if garment is not None:
        scales = None
        if scale == "frame":
            scales = {
                name: max(int(values.max()), 1) for name, values in tactile.items()
            }
        elif scale == "episode":
            scales = runtime.episode_scales
        garment.update(tactile, scales)
    return tactile


def sync_frame_ui(
    window: ReplayWindow,
    runtime: EpisodeRuntime,
    frame_index: int,
    tactile: dict[str, np.ndarray],
    heat_style: HeatStyle,
) -> None:
    episode = runtime.episode
    window.frame_label.text = (
        f"Frame {frame_index + 1} / {episode.frame_count}  |  "
        f"{episode.timestamps[frame_index]:.3f}s"
    )
    window.maxima_label.text = (
        f"Vest {int(tactile['vest'].max())}  |  "
        f"Left {int(tactile['left_arm'].max())}  |  "
        f"Right {int(tactile['right_arm'].max())}"
    )
    window.active_label.text = (
        f"Active (>{heat_style.noise_floor:g}): "
        f"Vest {int(np.count_nonzero(tactile['vest'] > heat_style.noise_floor))}  |  "
        f"Left {int(np.count_nonzero(tactile['left_arm'] > heat_style.noise_floor))}  |  "
        f"Right {int(np.count_nonzero(tactile['right_arm'] > heat_style.noise_floor))}"
    )
    window.set_frame(frame_index)


def load_isaac_runtime() -> None:
    global Gf, Sdf, UsdGeom, UsdLux, UsdShade
    global World, SingleArticulation, add_reference_to_stage, TactileGarment

    from pxr import Gf as _Gf
    from pxr import Sdf as _Sdf
    from pxr import UsdGeom as _UsdGeom
    from pxr import UsdLux as _UsdLux
    from pxr import UsdShade as _UsdShade
    from isaacsim.core.api import World as _World
    from isaacsim.core.prims import SingleArticulation as _SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage as _add_reference
    from gear_sonic.tactile_3d.scene import TactileGarment as _TactileGarment

    Gf, Sdf, UsdGeom, UsdLux, UsdShade = _Gf, _Sdf, _UsdGeom, _UsdLux, _UsdShade
    World = _World
    SingleArticulation = _SingleArticulation
    add_reference_to_stage = _add_reference
    TactileGarment = _TactileGarment


def run_catalog_smoke(
    catalog: ReplayCatalog,
    initial_selection_value: CatalogSelection,
    initial_episode: Episode,
    *,
    world,
    robot,
    garment,
    base_position: np.ndarray,
    args: argparse.Namespace,
) -> int:
    for dataset_position, dataset in enumerate(catalog.datasets):
        selection = CatalogSelection(dataset_position, 0)
        episode = (
            initial_episode
            if selection == initial_selection_value
            else load_catalog_episode(catalog, selection)
        )
        runtime = prepare_episode_runtime(episode, robot, args.scale)
        mapped = require_complete_joint_mapping(runtime, robot)
        apply_episode_frame(
            runtime,
            0,
            world=world,
            robot=robot,
            garment=garment,
            base_position=base_position,
            scale=args.scale,
            neutral_pose=args.neutral_pose,
        )
        world.step(render=False)
        metadata = dataset.episodes[0]
        print(
            f"[catalog-smoke] dataset={dataset.name} "
            f"episode={metadata.episode_index} frames={episode.frame_count} "
            f"mapped={mapped}/{_robot_dof_count(robot)}",
            flush=True,
        )
    print(
        f"[catalog-smoke] PASS datasets={len(catalog.datasets)} "
        f"source_digest={catalog.source_digest}",
        flush=True,
    )
    return 0


@dataclass
class ExternalViewRuntime:
    rep: object
    publisher: object
    render_product: object
    annotator: object
    period: float
    next_publish: float


def open_external_view(args: argparse.Namespace, camera) -> ExternalViewRuntime:
    import omni.replicator.core as rep

    from gear_sonic.tactile_3d.external_view import FramePublisher

    directory = args.external_view_dir.expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=True)
    publisher = FramePublisher(
        directory / "frames.mmap",
        directory / "commands.sock",
        args.width,
        args.height,
    )
    render_product = None
    annotator = None
    try:
        render_product = rep.create.render_product(camera, (args.width, args.height))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([render_product])
    except Exception:
        try:
            if annotator is not None and render_product is not None:
                annotator.detach([render_product])
        finally:
            try:
                if render_product is not None:
                    render_product.destroy()
            finally:
                publisher.close()
        raise
    return ExternalViewRuntime(
        rep=rep,
        publisher=publisher,
        render_product=render_product,
        annotator=annotator,
        period=1.0 / args.external_view_fps,
        next_publish=time.monotonic(),
    )


def publish_external_frame(
    external: ExternalViewRuntime,
    runtime: EpisodeRuntime,
    frame_index: int,
    *,
    playing: bool,
    browser: BrowserState | None,
) -> None:
    external.rep.orchestrator.step(
        rt_subframes=1,
        delta_time=0.0,
        pause_timeline=False,
    )
    image = validated_external_rgb(external.annotator.get_data())
    external.publisher.publish(
        image,
        external_frame_metadata(
            runtime,
            frame_index,
            playing=playing,
            browser=browser,
        ),
    )


def close_external_view(external: ExternalViewRuntime) -> None:
    """Release Replicator and IPC resources in their required shutdown order."""
    try:
        external.annotator.detach([external.render_product])
    finally:
        try:
            external.render_product.destroy()
        finally:
            try:
                external.rep.orchestrator.wait_until_complete()
            finally:
                external.publisher.close()


def run_replay(
    args: argparse.Namespace,
    app,
    episode: Episode,
    catalog: ReplayCatalog | None,
    selection: CatalogSelection | None,
) -> int:
    calibration = Calibration.load(args.calibration)
    heat_style = HeatStyle(
        noise_floor=args.noise_floor,
        saturation=args.heat_saturation,
    )
    world = World(stage_units_in_meters=1.0)
    # This is a data visualizer, not a free-dynamics simulation. Advancing
    # render frames with gravity enabled collapses the uncommanded articulation.
    world.get_physics_context().set_gravity(0.0)
    stage = world.stage
    add_environment(stage, args.view)
    add_reference_to_stage(str(args.robot_usd.resolve()), "/World/G1")
    robot = world.scene.add(SingleArticulation("/World/G1", name="g1"))
    garment = None if args.robot_only else TactileGarment(stage, calibration, heat_style)
    camera = set_camera(stage, args.width, args.height, args.view, args.shot)
    world.reset()
    world.step(render=False)
    if not args.headless:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        viewport.set_active_camera(camera)
        print(f"[tactile-3d] viewport camera: {viewport.camera_path}", flush=True)

    base_position = np.asarray([0.0, 0.0, 0.793], dtype=np.float32)
    runtime = prepare_episode_runtime(episode, robot, args.scale)
    if catalog is not None:
        require_complete_joint_mapping(runtime, robot)
    robot.set_world_pose(
        position=base_position, orientation=runtime.base_orientations[0]
    )
    mapped = sum(index >= 0 for index in runtime.source_indices)
    print(
        f"[tactile-3d] mapped {mapped}/{len(robot.dof_names)} Isaac joints; "
        f"{episode.frame_count} frames @ {episode.fps:.1f} Hz",
        flush=True,
    )
    if garment is not None:
        print(
            f"[tactile-3d] taxels: {len(garment.taxels)} "
            "(vest 112 + sleeves 256 x 2)",
            flush=True,
        )

    if args.catalog_smoke:
        assert catalog is not None and selection is not None
        return run_catalog_smoke(
            catalog,
            selection,
            episode,
            world=world,
            robot=robot,
            garment=garment,
            base_position=base_position,
            args=args,
        )

    browser = (
        BrowserState(catalog, selection)
        if catalog is not None and selection is not None
        else None
    )
    commands: list[tuple[str, int | None]] = []
    control: dict[str, object] = {
        "frame": 0,
        "playing": True,
        "dirty": True,
        "reset_clock": False,
    }
    window = (
        None
        if args.headless
        else ReplayWindow(episode, commands, args.scale, heat_style, browser)
    )
    external = (
        open_external_view(args, camera)
        if args.external_view_dir is not None
        else None
    )
    last_tick = time.monotonic()
    render_once = args.render_frame >= 0
    completed_cycles = 0
    if render_once:
        control.update(
            frame=min(max(args.render_frame, 0), episode.frame_count - 1),
            playing=False,
            dirty=True,
        )

    try:
        while app.is_running():
            if external is not None:
                commands.extend(
                    map_external_command(command, value)
                    for command, value in external.publisher.poll_commands()
                )
            quit_requested = False
            while commands:
                command, value = commands.pop(0)
                if command == "quit":
                    quit_requested = True
                elif command == "play_pause" and not (
                    browser is not None and browser.pending is not None
                ):
                    control["playing"] = not bool(control["playing"])
                    control["reset_clock"] = True
                elif command == "frame":
                    control.update(
                        frame=min(
                            max(int(control["frame"]) + int(value or 0), 0),
                            runtime.episode.frame_count - 1,
                        ),
                        dirty=True,
                        playing=False,
                        reset_clock=True,
                    )
                elif command == "restart":
                    control.update(frame=0, dirty=True, reset_clock=True)
                elif command == "seek":
                    control.update(
                        frame=min(max(int(value or 0), 0), runtime.episode.frame_count - 1),
                        dirty=True,
                        reset_clock=True,
                    )
                elif command == "dataset" and browser is not None:
                    browser.request_dataset(int(value or 0))
                elif command == "episode" and browser is not None:
                    browser.request_episode(int(value or 0))
            if quit_requested:
                break

            if browser is not None and browser.pending is not None:
                if window is not None:
                    window.sync_browser(browser)
                    world.render()
                pending = browser.pending
                try:
                    next_episode = load_catalog_episode(catalog, pending)
                    next_runtime = prepare_episode_runtime(next_episode, robot, args.scale)
                    require_complete_joint_mapping(next_runtime, robot)
                except Exception as error:
                    browser.fail_pending(error)
                    print(f"[tactile-3d] {browser.status}", flush=True)
                else:
                    autoplay = browser.commit_pending()
                    runtime = next_runtime
                    completed_cycles = 0
                    control.update(
                        frame=0,
                        playing=autoplay,
                        dirty=True,
                        reset_clock=True,
                    )
                    metadata = browser.episode
                    print(
                        f"[tactile-3d] selected dataset={browser.dataset.name} "
                        f"episode={metadata.episode_index} frames={metadata.frames}",
                        flush=True,
                    )
                    if window is not None:
                        window.set_episode(runtime.episode)
                if window is not None:
                    window.sync_browser(browser)

            frame_index = int(control["frame"])
            pose_updated = False
            if bool(control["dirty"]):
                tactile = apply_episode_frame(
                    runtime,
                    frame_index,
                    world=world,
                    robot=robot,
                    garment=garment,
                    base_position=base_position,
                    scale=args.scale,
                    neutral_pose=args.neutral_pose,
                )
                if window is not None:
                    sync_frame_ui(window, runtime, frame_index, tactile, heat_style)
                control["dirty"] = False
                pose_updated = True
            if external is None:
                if pose_updated:
                    world.step(render=True)
                else:
                    world.render()
            elif pose_updated:
                world.step(render=False)

            now = time.monotonic()
            if external is not None and (
                render_once or now >= external.next_publish
            ):
                publish_external_frame(
                    external,
                    runtime,
                    frame_index,
                    playing=bool(control["playing"]),
                    browser=browser,
                )
                external.next_publish = max(
                    external.next_publish + external.period,
                    time.monotonic(),
                )

            if render_once:
                if external is None:
                    for _ in range(12):
                        world.render()
                    if args.screenshot:
                        capture(camera, args.screenshot, args.width, args.height)
                        for _ in range(4):
                            world.render()
                break

            now = time.monotonic()
            if bool(control["reset_clock"]):
                control["reset_clock"] = False
                last_tick = now
            if bool(control["playing"]) and now - last_tick >= runtime.period:
                steps = max(1, int((now - last_tick) / runtime.period))
                next_frame = frame_index + steps
                if next_frame >= runtime.episode.frame_count:
                    completed_cycles += 1
                    print(
                        f"[tactile-3d] completed playback cycle {completed_cycles}",
                        flush=True,
                    )
                    if args.cycles > 0 and completed_cycles >= args.cycles:
                        break
                    if args.auto_next and browser is not None:
                        if browser.request_episode(1, autoplay=True):
                            control["playing"] = False
                            if window is not None:
                                window.sync_browser(browser)
                        else:
                            control["playing"] = False
                        next_frame = runtime.episode.frame_count - 1
                    elif args.loop or args.cycles > 0:
                        next_frame %= runtime.episode.frame_count
                    else:
                        next_frame = runtime.episode.frame_count - 1
                        control["playing"] = False
                control.update(frame=next_frame, dirty=True)
                last_tick += steps * runtime.period
            if external is not None and not bool(control["dirty"]):
                deadlines = [external.next_publish]
                if bool(control["playing"]):
                    deadlines.append(last_tick + runtime.period)
                delay = min(min(deadlines) - time.monotonic(), 0.01)
                if delay > 0:
                    time.sleep(delay)
    finally:
        try:
            if window is not None:
                window.close()
        finally:
            if external is not None:
                close_external_view(external)
    return 0


def main() -> int:
    args = parse_args()
    try:
        catalog = load_catalog(args.catalog) if args.catalog is not None else None
        selection = (
            CatalogSelection(0, 0)
            if catalog is not None and args.catalog_smoke
            else initial_selection(catalog, args.dataset, args.episode)
            if catalog is not None
            else None
        )
        episode = (
            load_catalog_episode(catalog, selection)
            if catalog is not None and selection is not None
            else Episode.load(args.episode_npz)
        )
        validate_episode(episode)
    except Exception as error:
        print(f"[tactile-3d] input error: {error}", flush=True)
        return 2

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": args.headless,
            "width": args.width,
            "height": args.height,
            "anti_aliasing": args.anti_aliasing,
        }
    )
    try:
        load_isaac_runtime()
        return run_replay(args, app, episode, catalog, selection)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
