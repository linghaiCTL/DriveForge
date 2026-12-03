"""Color palettes and visual conventions for DriveForge World-Scenario rendering."""

from typing import Dict, Tuple
import numpy as np

# World-anchored terrain ground grid: muted slate-cyan, subtle depth-faded lines.
GROUND_GRID_COLOR = np.array([0.32, 0.43, 0.45], dtype=np.float32)
GROUND_GRID_LINE_WIDTH = 1.8

# Cuboid wireframe edge highlight color (RGB in [0, 1]).
BBOX_EDGE_COLOR = np.array([200.0 / 255.0, 200.0 / 255.0, 200.0 / 255.0], dtype=np.float32)
BBOX_EDGE_WIDTH = 2.0

# Default per-class 3D cuboid heading-gradient pairs: (front_rgb, rear_rgb) in [0, 255].
# Vertices on the +X (front) face take front_rgb; vertices on the -X (rear) face take rear_rgb.
BBOX_GRADIENT_PALETTE: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    # Canonical 5-class driving palette
    "Car": ((0, 46, 136), (126, 206, 255)),
    "Truck": ((204, 55, 0), (255, 192, 64)),
    "Pedestrian": ((148, 0, 62), (255, 124, 171)),
    "Cyclist": ((0, 80, 66), (102, 208, 198)),
    "Others": ((53, 26, 20), (166, 136, 125)),
    # Fine-grained PAV class aliases
    "automobile": ((0, 46, 136), (126, 206, 255)),
    "bus": ((168, 82, 0), (255, 196, 90)),
    "heavy_truck": ((92, 36, 140), (210, 146, 255)),
    "other_vehicle": ((0, 100, 145), (128, 225, 255)),
    "trailer": ((0, 116, 55), (135, 235, 150)),
    "train_or_tram_car": ((0, 66, 150), (112, 178, 255)),
    "person": ((142, 100, 0), (255, 226, 92)),
    "rider": ((40, 38, 145), (154, 150, 255)),
    "stroller": ((145, 12, 55), (255, 136, 178)),
    "animal": ((0, 102, 118), (118, 220, 232)),
    "protruding_object": ((88, 64, 40), (210, 174, 128)),
}

# HD-map element colors (RGB in [0, 255]) for mapped datasets (Waymo / nuScenes / mapped PAV).
HDMAP_COLORS_DEFAULT: Dict[str, Tuple[int, int, int]] = {
    "lanelines": (98, 183, 249),
    "lanes": (70, 130, 210),
    "road_boundaries": (253, 1, 232),
    "crosswalks": (139, 93, 255),
    "wait_lines": (108, 179, 59),
    "poles": (183, 69, 177),
    "road_markings": (20, 254, 185),
    "traffic_signs": (8, 2, 255),
    "traffic_lights": (100, 100, 100),
}

HDMAP_COLORS_PAV: Dict[str, Tuple[int, int, int]] = {
    "lanes": (70, 130, 210),
    "lanelines": (245, 215, 70),
    "road_boundaries": (210, 210, 210),
    "crosswalks": (90, 190, 115),
    "wait_lines": (108, 179, 59),
    "traffic_lights": (100, 100, 100),
}


def bbox_vertex_colors(object_type: str) -> np.ndarray:
    """Return an ``(8, 3)`` float32 RGB array in ``[0, 1]`` encoding front-to-rear heading gradient."""
    front_rgb, rear_rgb = BBOX_GRADIENT_PALETTE.get(object_type, BBOX_GRADIENT_PALETTE["Others"])
    colors = np.zeros((8, 3), dtype=np.float32)
    colors[[0, 1, 4, 5]] = np.asarray(front_rgb, dtype=np.float32) / 255.0
    colors[[2, 3, 6, 7]] = np.asarray(rear_rgb, dtype=np.float32) / 255.0
    return colors
