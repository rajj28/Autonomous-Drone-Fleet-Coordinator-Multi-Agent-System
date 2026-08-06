"""Observability hooks for the agent graph.

If LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY are set, LangGraph/
LangChain trace this graph's runs to LangSmith automatically -- no extra
code needed here. This module adds a lightweight structured event log on
top of that, and is the only thing that runs when no LangSmith key is
configured (e.g. running the demo fully offline).
"""
import os
import time
import json

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
TRACING_ENABLED = bool(LANGSMITH_API_KEY) and os.getenv("LANGCHAIN_TRACING_V2") == "true"

_EVENT_LOG = []


def record_event(agent_name: str, event: str, payload: dict):
    """Record a structured trace event. Always logs locally; if LangSmith
    tracing is configured, the LangGraph run itself is also traced there.
    """
    entry = {"ts": time.time(), "agent": agent_name, "event": event, "payload": payload}
    _EVENT_LOG.append(entry)
    print(f"[trace] {agent_name:>10} | {event:<12} | {json.dumps(payload, default=str)}")


def get_event_log():
    """Return the in-memory trace log for the current process (used by tests/demo)."""
    return list(_EVENT_LOG)
