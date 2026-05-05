"""Minimal LangSmith observability hooks (trace events)."""
import os
import time

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")


def record_event(agent_name: str, event: str, payload: dict):
    # Replace with LangSmith SDK calls; here we print/log for local debugging
    ts = time.time()
    print(f"[langsmith] {ts} - {agent_name} - {event} - {payload}")
