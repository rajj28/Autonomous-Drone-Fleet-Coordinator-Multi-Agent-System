"""Planning agent: creates mission plans from perception + SOP/context."""
from typing import Dict, Any


class PlanningAgent:
    def __init__(self, name: str = "planning"):
        self.name = name

    def plan(self, enriched_perception: Dict[str, Any]) -> Dict[str, Any]:
        """Produce a simple plan dict. Replace with LLM-based planner."""
        telemetry = enriched_perception.get("telemetry", {})
        # Very simple rule-based plan for demo
        plan = {
            "mission": "inspect_area",
            "waypoints": [telemetry.get("location", "unknown")],
            "altitude_m": 30,
        }
        return {"plan": plan, "context": enriched_perception.get("context")}
