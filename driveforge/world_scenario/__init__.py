"""DriveForge terrain-aware World-Scenario conditioning renderer (world-anchored ground grid + 3D boxes + HD map)."""

from driveforge.world_scenario.ground_grid import build_world_ground_grid, estimate_ground_offset
from driveforge.world_scenario.projection import CameraProjector
from driveforge.world_scenario.renderer import (
    DepthBufferCanvas,
    build_cuboid_corners,
    render_world_scenario_frame,
    render_world_scenario_videos,
)

__all__ = [
    "CameraProjector",
    "DepthBufferCanvas",
    "build_cuboid_corners",
    "build_world_ground_grid",
    "estimate_ground_offset",
    "render_world_scenario_frame",
    "render_world_scenario_videos",
]
