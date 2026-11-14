"""Auditable tactile-channel to garment-grid mapping.

Coordinate convention
---------------------
Vest grids are written row-major, top-to-bottom.  Column zero is the left edge
of the corresponding vendor *view*: front-view left for ``front_chest`` and
rear-view left for ``back``.  This distinction matters because those two view
directions have opposite anatomical left/right.

The two JQGY-YL-132 sleeves use the same 16 x 16 electrical layout.  In the
flat sensor sheet, columns run along the arm and rows run around it.  The
electrical order is 129..256 followed by 1..128, matching the repository's
``ARM_REGION``.  The files available in this repository do not prove which
physical edge is the proximal edge or where the sleeve seam was placed during
installation.  Those two installation-dependent choices are therefore
explicit calibration transforms rather than hidden guesses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Region:
    key: str
    rows: int
    cols: int
    channels: tuple[int, ...]
    physical_view: str

    def __post_init__(self) -> None:
        expected = self.rows * self.cols
        if len(self.channels) != expected:
            raise ValueError(f"{self.key}: {len(self.channels)} channels != {expected}")


VEST_REGIONS: tuple[Region, ...] = (
    Region(
        "front_chest",
        6,
        8,
        (
            195, 211, 227, 243, 3, 19, 35, 51,
            196, 212, 228, 244, 4, 20, 36, 52,
            197, 213, 229, 245, 5, 21, 37, 53,
            198, 214, 230, 246, 6, 22, 38, 54,
            199, 215, 231, 247, 7, 23, 39, 55,
            200, 216, 232, 248, 8, 24, 40, 56,
        ),
        "front",
    ),
    Region(
        "back",
        5,
        8,
        (
            58, 42, 26, 10, 250, 234, 218, 202,
            59, 43, 27, 11, 251, 235, 219, 203,
            60, 44, 28, 12, 252, 236, 220, 204,
            61, 45, 29, 13, 253, 237, 221, 205,
            62, 46, 30, 14, 254, 238, 222, 206,
        ),
        "rear",
    ),
    Region("left_arm", 2, 4, (79, 95, 111, 127, 80, 96, 112, 128), "rear"),
    Region("left_shoulder", 1, 4, (9, 25, 41, 57), "rear"),
    Region("right_arm", 2, 4, (177, 162, 146, 130, 178, 161, 145, 129), "rear"),
    Region("right_shoulder", 1, 4, (249, 233, 217, 201), "rear"),
)

REGION_BY_KEY = {region.key: region for region in VEST_REGIONS}

# One-based raw-array channel numbers.  This must remain a permutation of
# 1..256.  Left and right sleeves have separate streams but the same layout.
ARM_CHANNELS: tuple[int, ...] = tuple(range(129, 257)) + tuple(range(1, 129))


@dataclass(frozen=True)
class GridTransform:
    """Installation/orientation transform on a rectangular sensor grid."""

    flip_rows: bool = False
    flip_cols: bool = False
    row_shift: int = 0

    @classmethod
    def from_dict(cls, value: dict[str, object] | None) -> "GridTransform":
        value = value or {}
        return cls(
            flip_rows=bool(value.get("flip_rows", False)),
            flip_cols=bool(value.get("flip_cols", False)),
            row_shift=int(value.get("row_shift", 0)),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "flip_rows": self.flip_rows,
            "flip_cols": self.flip_cols,
            "row_shift": self.row_shift,
        }


@dataclass(frozen=True)
class Calibration:
    vest: dict[str, GridTransform] = field(default_factory=dict)
    left_sleeve: GridTransform = GridTransform()
    right_sleeve: GridTransform = GridTransform()

    @classmethod
    def load(cls, path: str | Path | None) -> "Calibration":
        if path is None:
            return DEFAULT_CALIBRATION
        with Path(path).open(encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            vest={
                key: GridTransform.from_dict(value)
                for key, value in dict(raw.get("vest", {})).items()
            },
            left_sleeve=GridTransform.from_dict(raw.get("left_sleeve")),
            right_sleeve=GridTransform.from_dict(raw.get("right_sleeve")),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "vest": {key: value.as_dict() for key, value in self.vest.items()},
            "left_sleeve": self.left_sleeve.as_dict(),
            "right_sleeve": self.right_sleeve.as_dict(),
        }


DEFAULT_CALIBRATION = Calibration()


def _reshape(values: Sequence[int], rows: int, cols: int) -> list[list[int]]:
    if len(values) != rows * cols:
        raise ValueError(f"cannot reshape {len(values)} values as {rows}x{cols}")
    return [list(values[row * cols : (row + 1) * cols]) for row in range(rows)]


def apply_grid_transform(
    grid: Sequence[Sequence[int]], transform: GridTransform
) -> list[list[int]]:
    result = [list(row) for row in grid]
    if not result:
        return result
    if transform.flip_rows:
        result.reverse()
    if transform.flip_cols:
        result = [list(reversed(row)) for row in result]
    shift = transform.row_shift % len(result)
    if shift:
        result = result[-shift:] + result[:-shift]
    return result


def channels_for_region(
    region: str | Region, calibration: Calibration = DEFAULT_CALIBRATION
) -> list[list[int]]:
    spec = REGION_BY_KEY[region] if isinstance(region, str) else region
    grid = _reshape(spec.channels, spec.rows, spec.cols)
    return apply_grid_transform(grid, calibration.vest.get(spec.key, GridTransform()))


def sleeve_channel_grid(
    side: str, calibration: Calibration = DEFAULT_CALIBRATION
) -> list[list[int]]:
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    transform = calibration.left_sleeve if side == "left" else calibration.right_sleeve
    return apply_grid_transform(_reshape(ARM_CHANNELS, 16, 16), transform)


def flatten(grid: Iterable[Iterable[int]]) -> list[int]:
    return [value for row in grid for value in row]


def validate_mapping() -> None:
    vest = [channel for region in VEST_REGIONS for channel in region.channels]
    if len(vest) != 112 or len(set(vest)) != 112:
        raise ValueError("vest mapping must contain exactly 112 unique channels")
    if any(channel < 1 or channel > 256 for channel in vest):
        raise ValueError("vest channel outside 1..256")
    if sorted(ARM_CHANNELS) != list(range(1, 257)):
        raise ValueError("sleeve mapping must be a permutation of 1..256")


validate_mapping()
