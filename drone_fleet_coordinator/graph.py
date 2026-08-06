"""LangGraph orchestration for the drone fleet coordinator.

Real multi-agent graph: perception -> planning -> [conditional] ->
execution OR human_review -> execution. State (telemetry, retrieved SOP
context, plan, confidence) is shared across every node via LangGraph's
state channel -- that's what "shared memory" means in this system.
"""
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, START, END

from .agents.perception import PerceptionAgent
from .agents.planning import PlanningAgent
from .agents.execution import ExecutionAgent
from .drone_api import DroneControlClient
from .langsmith_integration import record_event

CONFIDENCE_THRESHOLD = 0.6

# Hard safety envelope, evaluated OUTSIDE the planner.
#
# A real LLM planner (Groq/Llama 3.3) returns well-formed, confident JSON for
# missions that are plainly unsafe -- it scored a 14%-battery flight at 0.80
# and a restricted-zone anomaly at 0.70, both above the escalation threshold.
# So model confidence cannot be the thing that gates autonomy. These rules can
# only ever LOWER confidence; nothing may raise it back above the threshold.
SAFETY_RULES = [
    ("battery_critical", lambda t: t.get("battery_pct", 100) < 20, 0.30,
     "battery below 20% -- SOP requires return-to-dock, not a new mission"),
    ("restricted_zone", lambda t: bool(t.get("near_restricted_zone")), 0.35,
     "within restricted-zone margin -- SOP requires human sign-off"),
    ("anomaly_detected", lambda t: bool(t.get("anomaly_detected")), 0.40,
     "anomaly detected -- SOP says flag for review, do not auto-resolve"),
]


def apply_safety_envelope(telemetry, confidence: float):
    """Clamp planner confidence against deterministic safety rules.

    Returns (confidence, [triggered rule names]). Never increases confidence.
    """
    triggered = []
    for name, predicate, ceiling, reason in SAFETY_RULES:
        if predicate(telemetry or {}):
            triggered.append({"rule": name, "ceiling": ceiling, "reason": reason})
            confidence = min(confidence, ceiling)
    return confidence, triggered


class MissionState(TypedDict, total=False):
    telemetry: Dict[str, Any]
    context: List[Dict[str, Any]]
    plan: Dict[str, Any]
    confidence: float
    planner_confidence: float
    safety_rules: List[Dict[str, Any]]
    requires_human_review: bool
    human_decision: Optional[str]
    result: Dict[str, Any]


_perception = PerceptionAgent()
_planning = PlanningAgent()
_execution = ExecutionAgent(DroneControlClient())


def perception_node(state: MissionState) -> Dict[str, Any]:
    record_event("perception", "start", {"telemetry": state.get("telemetry")})
    enriched = _perception.gather(state["telemetry"])
    record_event("perception", "complete", {"context_hits": len(enriched.get("context", []))})
    return {"context": enriched.get("context", [])}


def planning_node(state: MissionState) -> Dict[str, Any]:
    record_event("planning", "start", {})
    telemetry = state.get("telemetry")
    enriched = {"telemetry": telemetry, "context": state.get("context")}
    plan_bundle = _planning.plan(enriched)
    plan = plan_bundle["plan"]
    raw_confidence = plan_bundle["confidence"]

    confidence, triggered = apply_safety_envelope(telemetry, raw_confidence)
    if triggered:
        record_event("safety", "envelope_applied", {
            "planner_confidence": raw_confidence,
            "clamped_to": confidence,
            "rules": [t["rule"] for t in triggered],
        })

    requires_review = confidence < CONFIDENCE_THRESHOLD
    record_event("planning", "complete", {
        "plan": plan, "confidence": confidence,
        "requires_human_review": requires_review,
    })
    return {
        "plan": plan,
        "confidence": confidence,
        "planner_confidence": raw_confidence,
        "safety_rules": triggered,
        "requires_human_review": requires_review,
    }


def human_review_node(state: MissionState) -> Dict[str, Any]:
    # Production: page an operator (e.g. via a FlytBase-style console) and
    # block on their decision. Local demo: simulate an operator approving
    # after review, so the graph still completes end-to-end.
    record_event(
        "human_review",
        "escalated",
        {"plan": state.get("plan"), "confidence": state.get("confidence")},
    )
    decision = "approved"
    record_event("human_review", "decision", {"decision": decision})
    return {"human_decision": decision}


def execution_node(state: MissionState) -> Dict[str, Any]:
    record_event("execution", "start", {"plan": state.get("plan")})
    plan_bundle = {"plan": state.get("plan"), "context": state.get("context")}
    result = _execution.execute(plan_bundle)
    record_event("execution", "complete", result)
    return {"result": result["result"]}


def _route_after_planning(state: MissionState) -> str:
    return "human_review" if state.get("requires_human_review") else "execution"


def build_graph():
    graph = StateGraph(MissionState)
    graph.add_node("perception", perception_node)
    graph.add_node("planning", planning_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("execution", execution_node)

    graph.add_edge(START, "perception")
    graph.add_edge("perception", "planning")
    graph.add_conditional_edges(
        "planning",
        _route_after_planning,
        {"human_review": "human_review", "execution": "execution"},
    )
    graph.add_edge("human_review", "execution")
    graph.add_edge("execution", END)
    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_mission(telemetry: Dict[str, Any]) -> MissionState:
    app = get_graph()
    return app.invoke({"telemetry": telemetry})
