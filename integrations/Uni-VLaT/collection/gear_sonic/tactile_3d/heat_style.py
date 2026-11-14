"""Pure tactile heat styling shared by Isaac rendering and tests."""

from __future__ import annotations

from dataclasses import dataclass
import math


_STOPS = (
    (0.00, (0.006, 0.004, 0.020)),
    (0.25, (0.225, 0.055, 0.430)),
    (0.48, (0.560, 0.070, 0.360)),
    (0.70, (0.930, 0.220, 0.145)),
    (0.87, (0.995, 0.590, 0.075)),
    (1.00, (0.995, 0.998, 0.650)),
)


@dataclass(frozen=True)
class HeatStyle:
    """Stable raw-value scale with a visible low-contact color floor."""

    noise_floor: float = 0.0
    saturation: float = 64.0
    gamma: float = 0.65
    active_color_floor: float = 0.25

    def __post_init__(self) -> None:
        values = (
            self.noise_floor,
            self.saturation,
            self.gamma,
            self.active_color_floor,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("heat style values must be finite")
        if self.noise_floor < 0 or self.saturation <= self.noise_floor:
            raise ValueError("saturation must be greater than a non-negative noise floor")
        if self.gamma <= 0 or not 0 <= self.active_color_floor <= 1:
            raise ValueError("gamma must be positive and active color floor must be in [0, 1]")

    def active(self, value: float) -> bool:
        return float(value) > self.noise_floor

    def level(self, value: float, vmax: float | None = None) -> float:
        if not self.active(value):
            return 0.0
        upper = (
            self.saturation
            if vmax is None
            else max(float(vmax), self.noise_floor + 1.0)
        )
        normalized = min(
            max((float(value) - self.noise_floor) / (upper - self.noise_floor), 0.0),
            1.0,
        )
        return self.active_color_floor + (1.0 - self.active_color_floor) * normalized**self.gamma

    def color(self, value: float, vmax: float | None = None) -> tuple[float, float, float]:
        level = self.level(value, vmax)
        for index in range(len(_STOPS) - 1):
            x0, c0 = _STOPS[index]
            x1, c1 = _STOPS[index + 1]
            if level <= x1:
                blend = (level - x0) / (x1 - x0)
                return tuple(
                    c0[channel] * (1.0 - blend) + c1[channel] * blend
                    for channel in range(3)
                )
        return _STOPS[-1][1]


DEFAULT_HEAT_STYLE = HeatStyle()


def heat_level(value: float, vmax: float | None = None) -> float:
    return DEFAULT_HEAT_STYLE.level(value, vmax)


def heat_color(value: float, vmax: float | None = None) -> tuple[float, float, float]:
    return DEFAULT_HEAT_STYLE.color(value, vmax)
