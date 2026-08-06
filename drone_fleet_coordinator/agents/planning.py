"""Planning agent: turns perception + retrieved SOP context into a mission
plan with a confidence score.

If OPENAI_API_KEY is set, uses a real GPT-4o-mini call (via LangChain) to
reason over the retrieved SOPs and telemetry. Otherwise falls back to a
deterministic heuristic planner so the demo always runs offline.
"""
import os
import json
from typing import Dict, Any

_OPENAI_KEY = os.getenv("OPENAI_API_KEY")


class PlanningAgent:
    def __init__(self, name: str = "planning"):
        self.name = name
        self._llm = None
        if _OPENAI_KEY:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def plan(self, enriched_perception: Dict[str, Any]) -> Dict[str, Any]:
        telemetry = enriched_perception.get("telemetry", {})
        context = enriched_perception.get("context", [])

        if telemetry.get("mission_type") == "precision_spray":
            # Deterministic geometry + zone-analysis planner, not an LLM call:
            # the same field always yields the same plan.
            return self._plan_spray_mission(telemetry)
        if self._llm is not None:
            return self._plan_with_llm(telemetry, context)
        return self._plan_heuristic(telemetry, context)

    def _plan_spray_mission(self, telemetry) -> Dict[str, Any]:
        from ..spraying.mission import build_default_spray_mission

        mission = build_default_spray_mission()
        plan = {
            "mission": "precision_spray",
            "field": mission["field"],
            "area": mission["area"],
            "spray": mission["spray"],
            "path_km": mission["path_km"],
            "est_flight_min": mission["est_flight_min"],
            "waypoint_count": len(mission["waypoints"]),
            "reasoning": "variable-rate plan from field grid + per-zone health index",
        }
        return {"plan": plan, "confidence": 0.85}

    def _plan_with_llm(self, telemetry, context) -> Dict[str, Any]:
        sop_text = "\n".join(f"- {c['text']}" for c in context) or "No matching SOPs found."
        prompt = (
            "You are a drone mission planner. Given telemetry and relevant "
            "SOPs, output STRICT JSON with keys: mission (string), "
            "waypoints (list of strings), altitude_m (number), "
            "confidence (0-1 float, how confident you are this plan is "
            "safe to auto-execute without a human), reasoning (short string).\n\n"
            f"Telemetry: {json.dumps(telemetry)}\n\nRelevant SOPs:\n{sop_text}"
        )
        response = self._llm.invoke(prompt)
        try:
            content = response.content.strip()
            if content.startswith("```"):
                content = content.strip("`").split("\n", 1)[-1]
            parsed = json.loads(content)
        except (json.JSONDecodeError, AttributeError):
            # LLM didn't return clean JSON -- fail safe to human review
            return {
                "plan": {"mission": "unparsed_llm_output", "waypoints": [], "altitude_m": 0},
                "confidence": 0.0,
            }
        plan = {
            "mission": parsed.get("mission", "inspect_area"),
            "waypoints": parsed.get("waypoints", [telemetry.get("location", "unknown")]),
            "altitude_m": parsed.get("altitude_m", 30),
            "reasoning": parsed.get("reasoning", ""),
        }
        return {"plan": plan, "confidence": float(parsed.get("confidence", 0.5))}

    def _plan_heuristic(self, telemetry, context) -> Dict[str, Any]:
        """Deterministic fallback planner -- no LLM call required."""
        battery = telemetry.get("battery_pct", 100)
        anomaly = telemetry.get("anomaly_detected", False)
        near_restricted = telemetry.get("near_restricted_zone", False)

        confidence = 0.9
        mission = "routine_inspection"

        if battery < 20:
            mission = "return_to_dock"
            confidence = 0.3
        elif anomaly:
            mission = "flag_for_review"
            confidence = 0.4
        elif near_restricted:
            mission = "restricted_zone_patrol"
            confidence = 0.35

        plan = {
            "mission": mission,
            "waypoints": [telemetry.get("location", "unknown")],
            "altitude_m": 30,
            "reasoning": f"heuristic fallback (no OPENAI_API_KEY set); matched {len(context)} SOP(s)",
        }
        return {"plan": plan, "confidence": confidence}
