"""Live demo entrypoint for the Autonomous Drone Fleet Coordinator.

Run: python demo.py

Walks three simulated telemetry scenarios through the real multi-agent
LangGraph (perception -> planning -> [human review if low confidence] ->
execution), printing the full trace so you can see the agents reason and
hand off to each other.

No API keys required to run this. Set OPENAI_API_KEY in a .env file (see
.env.example) to have the planning agent reason with GPT-4o-mini instead
of the deterministic fallback planner.
"""
import json
from dotenv import load_dotenv

load_dotenv()

from drone_fleet_coordinator.graph import run_mission  # noqa: E402

SCENARIOS = [
    {
        "name": "Routine solar farm patrol",
        "telemetry": {
            "location": "solar-farm-north-block-4",
            "battery_pct": 85,
            "anomaly_detected": False,
            "near_restricted_zone": False,
        },
    },
    {
        "name": "Low battery mid-mission",
        "telemetry": {
            "location": "solar-farm-south-block-1",
            "battery_pct": 14,
            "anomaly_detected": False,
            "near_restricted_zone": False,
        },
    },
    {
        "name": "Thermal anomaly near restricted zone",
        "telemetry": {
            "location": "substation-perimeter-east",
            "battery_pct": 62,
            "anomaly_detected": True,
            "near_restricted_zone": True,
        },
    },
    {
        "name": "Precision spray mission over mapped farm",
        "telemetry": {
            "mission_type": "precision_spray",
            "location": "demo-farm-pune-satara-road",
            "battery_pct": 96,
            "anomaly_detected": False,
            "near_restricted_zone": False,
        },
    },
]


def main():
    for i, scenario in enumerate(SCENARIOS, start=1):
        print("\n" + "=" * 70)
        print(f"Scenario {i}: {scenario['name']}")
        print("=" * 70)
        final_state = run_mission(scenario["telemetry"])
        print("\n--- Final state ---")
        print(json.dumps(final_state, indent=2, default=str))


if __name__ == "__main__":
    main()
