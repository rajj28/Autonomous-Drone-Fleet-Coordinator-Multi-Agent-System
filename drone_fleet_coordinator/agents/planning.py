"""Planning agent: turns perception + retrieved SOP context into a mission
plan with a confidence score.

Uses a real LLM when one is configured, and a deterministic heuristic
planner otherwise, so the demo always runs offline with no keys.

Provider is chosen by whichever key is present:
  GROQ_API_KEY    -> Groq (OpenAI-compatible endpoint, Llama 3.3 70B)
  OPENAI_API_KEY  -> OpenAI (gpt-4o-mini)

Both go through langchain_openai.ChatOpenAI; Groq only needs a base_url,
which is why supporting it costs one extra argument rather than a second
code path.
"""
import os
import json
from typing import Dict, Any

_GROQ_KEY = os.getenv("GROQ_API_KEY")
_OPENAI_KEY = os.getenv("OPENAI_API_KEY")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


class PlanningAgent:
    def __init__(self, name: str = "planning"):
        self.name = name
        self._llm = None
        self.provider = "heuristic"
        self.model = None

        if _GROQ_KEY:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(model=GROQ_MODEL, temperature=0,
                                   api_key=_GROQ_KEY, base_url=GROQ_BASE_URL)
            self.provider, self.model = "groq", GROQ_MODEL
        elif _OPENAI_KEY:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
            self.provider, self.model = "openai", OPENAI_MODEL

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
        try:
            response = self._llm.invoke(prompt)
            content = response.content.strip()
            if content.startswith("```"):
                content = content.strip("`").split("\n", 1)[-1]
            # Some models wrap JSON in prose; take the outermost object.
            start, end = content.find("{"), content.rfind("}")
            if start != -1 and end > start:
                content = content[start:end + 1]
            parsed = json.loads(content)
        except Exception:
            # Unparseable output, or the provider was unreachable. Either way
            # this must fail toward a human, never toward autonomous execution.
            return {
                "plan": {"mission": "unparsed_llm_output", "waypoints": [], "altitude_m": 0,
                         "reasoning": f"{self.provider} planner returned no usable plan"},
                "confidence": 0.0,
            }
        plan = {
            "mission": parsed.get("mission", "inspect_area"),
            "waypoints": parsed.get("waypoints", [telemetry.get("location", "unknown")]),
            "altitude_m": parsed.get("altitude_m", 30),
            "reasoning": parsed.get("reasoning", ""),
            "planner": f"{self.provider}:{self.model}",
        }
        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.0
        return {"plan": plan, "confidence": max(0.0, min(1.0, confidence))}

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
