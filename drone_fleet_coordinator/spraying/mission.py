"""Assemble the full precision-spray mission for the demo field.

The demo field is an irregular six-point plot near Pune (~13 acres) --
the boundary is what a drone survey or a traced satellite image would
produce as GPS points.
"""
from typing import Dict

from .field import Field
from .health import assign_health
from .planner import build_spray_plan, plan_coverage_path

DEMO_FIELD = Field(
    "demo-farm-pune-satara-road",
    [
        (18.4402, 73.8553),
        (18.4415, 73.8556),
        (18.4420, 73.8572),
        (18.4410, 73.8581),
        (18.4398, 73.8576),
        (18.4395, 73.8560),
    ],
)


def build_default_spray_mission(cell_m: float = 20.0) -> Dict:
    field = DEMO_FIELD
    cells = field.grid(cell_m)
    assign_health(cells)
    spray = build_spray_plan(cells)
    path = plan_coverage_path(cells)
    return {
        "field": field.name,
        "area": field.area_report(),
        "spray": spray,
        "path_km": path["path_km"],
        "est_flight_min": path["est_flight_min"],
        "cells": cells,
        "waypoints": path["waypoints"],
    }
