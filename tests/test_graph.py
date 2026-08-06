"""Tests for the drone fleet coordinator's multi-agent graph."""
from drone_fleet_coordinator.graph import run_mission
from drone_fleet_coordinator.vectorstore import query as vector_query


def test_nominal_mission_executes_without_human_review():
    state = run_mission({
        "location": "solar-farm-test",
        "battery_pct": 90,
        "anomaly_detected": False,
        "near_restricted_zone": False,
    })
    assert state["requires_human_review"] is False
    assert state["result"]["status"] == "accepted"


def test_low_battery_triggers_human_review():
    state = run_mission({
        "location": "solar-farm-test",
        "battery_pct": 8,
        "anomaly_detected": False,
        "near_restricted_zone": False,
    })
    assert state["requires_human_review"] is True
    assert state.get("human_decision") == "approved"
    assert state["result"]["status"] == "accepted"  # execution still runs after approval


def test_vectorstore_returns_relevant_sop():
    hits = vector_query("default", "battery is critically low, what do I do", top_k=1)
    assert len(hits) >= 1
    assert "battery" in hits[0]["text"].lower()


def test_vectorstore_handles_irrelevant_query():
    hits = vector_query("default", "asdkjaslkdj nonsense query zzz", top_k=3)
    assert isinstance(hits, list)
