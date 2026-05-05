from drone_fleet_coordinator.agents import PerceptionAgent, PlanningAgent, ExecutionAgent
from drone_fleet_coordinator.drone_api import DroneControlClient


def test_perception_and_planning_flow():
    telemetry = {"location": "LZ-1", "battery": 95}
    p = PerceptionAgent()
    enriched = p.gather(telemetry)
    pl = PlanningAgent()
    plan = pl.plan(enriched)
    assert isinstance(plan, dict)


def test_execution_stub():
    client = DroneControlClient()
    ex = ExecutionAgent(client)
    out = ex.execute({"plan": {"mission": "inspect"}})
    assert out["result"]["status"] == "accepted"
