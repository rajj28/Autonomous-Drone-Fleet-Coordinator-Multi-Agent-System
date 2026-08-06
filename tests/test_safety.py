"""Tests for the safety envelope that sits outside the planner.

These exist because a real LLM planner (Groq/Llama 3.3 70B) scored a
14%-battery mission at 0.80 confidence and a restricted-zone anomaly at
0.70 -- both above the escalation threshold. Model confidence therefore
cannot be what gates autonomy.
"""
import pytest

from drone_fleet_coordinator.graph import (
    apply_safety_envelope, run_mission, CONFIDENCE_THRESHOLD,
)

UNSAFE = [
    pytest.param({"location": "x", "battery_pct": 14}, "battery_critical", id="low-battery"),
    pytest.param({"location": "x", "battery_pct": 90, "near_restricted_zone": True},
                 "restricted_zone", id="restricted-zone"),
    pytest.param({"location": "x", "battery_pct": 90, "anomaly_detected": True},
                 "anomaly_detected", id="anomaly"),
]


@pytest.mark.parametrize("telemetry,rule", UNSAFE)
def test_unsafe_telemetry_forces_review_even_at_max_confidence(telemetry, rule):
    """A planner claiming total certainty must not be able to bypass a gate."""
    confidence, triggered = apply_safety_envelope(telemetry, 1.0)
    assert confidence < CONFIDENCE_THRESHOLD
    assert rule in [t["rule"] for t in triggered]


def test_envelope_never_raises_confidence():
    """Rules may only clamp downward -- never rescue a low-confidence plan."""
    for telemetry in ({"battery_pct": 95}, {"battery_pct": 10},
                      {"battery_pct": 95, "anomaly_detected": True}):
        for raw in (0.0, 0.15, 0.5, 0.9, 1.0):
            clamped, _ = apply_safety_envelope(telemetry, raw)
            assert clamped <= raw


def test_safe_telemetry_is_left_alone():
    confidence, triggered = apply_safety_envelope(
        {"battery_pct": 88, "anomaly_detected": False, "near_restricted_zone": False}, 0.9)
    assert confidence == 0.9
    assert triggered == []


def test_most_restrictive_rule_wins():
    """Battery (0.30) must dominate anomaly (0.40) when both fire."""
    confidence, triggered = apply_safety_envelope(
        {"battery_pct": 5, "anomaly_detected": True}, 1.0)
    assert confidence == 0.30
    assert len(triggered) == 2


@pytest.mark.parametrize("telemetry,_rule", UNSAFE)
def test_graph_escalates_unsafe_missions_end_to_end(telemetry, _rule):
    """Whatever the planner says, the graph must route these to a human."""
    state = run_mission(dict(telemetry))
    assert state["requires_human_review"] is True
    assert state["safety_rules"], "no safety rule recorded on an unsafe mission"
    assert state.get("human_decision") == "approved"
    assert state["result"]["status"] == "accepted"
