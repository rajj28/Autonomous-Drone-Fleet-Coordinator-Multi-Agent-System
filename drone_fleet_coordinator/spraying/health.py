"""Per-cell crop-health index (0..1) -- synthetic NDVI stand-in.

Real pipeline: NDVI/NDRE computed from multispectral drone imagery and
sampled per grid cell. This module generates a deterministic,
spatially-correlated synthetic field instead (healthy base with a few
localised stress patches, plus mild noise) so the demo runs offline and
reproducibly. The planner only ever sees {cell -> health index}, so
swapping in a real raster sampler changes nothing downstream.
"""
import math
import random
from typing import List, Dict

# (x-fraction, y-fraction, radius as fraction of field extent, severity)
_STRESS_PATCHES = [
    (0.28, 0.62, 0.16, 0.55),
    (0.70, 0.30, 0.20, 0.45),
    (0.55, 0.82, 0.10, 0.35),
]


def assign_health(cells: List[Dict], seed: int = 42) -> None:
    """Attach a `health` value in [0.05, 0.95] to every cell, in place."""
    rng = random.Random(seed)
    xs = [c["center_xy"][0] for c in cells]
    ys = [c["center_xy"][1] for c in cells]
    x0, y0 = min(xs), min(ys)
    w = max(xs) - x0 or 1.0
    h = max(ys) - y0 or 1.0

    for cell in cells:
        x, y = cell["center_xy"]
        health = 0.85
        for fx, fy, rf, severity in _STRESS_PATCHES:
            px, py = x0 + fx * w, y0 + fy * h
            radius = rf * max(w, h)
            d2 = (x - px) ** 2 + (y - py) ** 2
            health -= severity * math.exp(-d2 / (2 * radius * radius))
        health += rng.uniform(-0.04, 0.04)
        cell["health"] = max(0.05, min(0.95, health))
