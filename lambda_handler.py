"""AWS Lambda handler for batching agent requests.

This is a lightweight entry point suitable for AWS Lambda. Replace stubs
with production code and ensure requirements are packaged for Lambda.
"""
import json
from drone_fleet_coordinator.agents import PerceptionAgent, PlanningAgent, ExecutionAgent
from drone_fleet_coordinator.drone_api import DroneControlClient
from drone_fleet_coordinator.langsmith_integration import record_event


def handler(event, context):
    # Simple event-driven handler expecting telemetry in event['telemetry']
    telemetry = event.get("telemetry", {})
    record_event("lambda", "invoke", {"telemetry_present": bool(telemetry)})

    p = PerceptionAgent()
    enriched = p.gather(telemetry)
    pl = PlanningAgent()
    plan = pl.plan(enriched)
    drone_client = DroneControlClient()
    ex = ExecutionAgent(drone_client)
    result = ex.execute(plan)

    record_event("lambda", "complete", {"status": result.get("result", {}).get("status")})

    return {"statusCode": 200, "body": json.dumps(result)}
