"""Isaac Sim tactile-garment replay for the G1 robot."""

from .mapping import (
    ARM_CHANNELS,
    DEFAULT_CALIBRATION,
    VEST_REGIONS,
    Calibration,
    GridTransform,
    Region,
    channels_for_region,
    sleeve_channel_grid,
)

__all__ = [
    "ARM_CHANNELS",
    "DEFAULT_CALIBRATION",
    "VEST_REGIONS",
    "Calibration",
    "GridTransform",
    "Region",
    "channels_for_region",
    "sleeve_channel_grid",
]
