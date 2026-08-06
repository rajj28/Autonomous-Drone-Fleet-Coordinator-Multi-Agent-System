"""Tests for the precision-spray mission: geometry accuracy, plan logic, graph routing."""
import math

from drone_fleet_coordinator.spraying.field import Field, M2_PER_ACRE
from drone_fleet_coordinator.spraying.mission import build_default_spray_mission
from drone_fleet_coordinator.graph import run_mission


def test_rectangle_area_accuracy():
    # A 300 m x 200 m rectangle at ~18.44N must measure 60,000 m2 (+/- 0.5%).
    lat0, lon0 = 18.4400, 73.8550
    dlat = 200 / 111_320.0
    dlon = 300 / (111_320.0 * math.cos(math.radians(lat0)))
    rect = Field("rect", [
        (lat0, lon0),
        (lat0 + dlat, lon0),
        (lat0 + dlat, lon0 + dlon),
        (lat0, lon0 + dlon),
    ])
    assert abs(rect.area_m2() - 60_000) / 60_000 < 0.005


def test_area_units_consistent():
    area = build_default_spray_mission()["area"]
    assert abs(area["acres"] * M2_PER_ACRE - area["m2"]) / area["m2"] < 0.01


def test_variable_rate_never_exceeds_uniform():
    spray = build_default_spray_mission()["spray"]
    assert 0 < spray["variable_rate_litres"] <= spray["uniform_litres"]
    assert 0 <= spray["savings_pct"] < 100


def test_path_covers_every_treated_cell():
    mission = build_default_spray_mission()
    treated = sum(1 for c in mission["cells"] if c["dose_l"] > 0)
    spray_on_waypoints = sum(1 for w in mission["waypoints"] if w["spray_on"])
    assert treated > 0
    assert spray_on_waypoints == treated


def test_graph_dispatches_spray_mission():
    state = run_mission({
        "mission_type": "precision_spray",
        "location": "demo-farm-pune-satara-road",
        "battery_pct": 96,
    })
    assert state["plan"]["mission"] == "precision_spray"
    assert state["requires_human_review"] is False
    assert "acres" in state["plan"]["area"]
    assert state["result"]["status"] == "accepted"
