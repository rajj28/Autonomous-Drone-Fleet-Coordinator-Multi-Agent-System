"""AWS Lambda handler for the drone fleet coordinator.

Not currently deployed -- this is the intended production entrypoint,
kept in sync with the local graph in drone_fleet_coordinator/graph.py so
deploying it later is a packaging exercise, not a rewrite.
"""
import json
from drone_fleet_coordinator.graph import run_mission


def handler(event, context):
    telemetry = event.get("telemetry", {})
    final_state = run_mission(telemetry)
    return {"statusCode": 200, "body": json.dumps(final_state, default=str)}
