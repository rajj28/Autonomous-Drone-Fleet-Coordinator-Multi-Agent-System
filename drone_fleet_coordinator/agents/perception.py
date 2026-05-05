"""Perception agent: gathers sensor/context data and enriches with RAG retrieval."""
from typing import Dict, Any
from ..rag import retrieve_context


class PerceptionAgent:
    def __init__(self, name: str = "perception"):
        self.name = name

    def gather(self, raw_telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Gather and enrich sensor data using RAG retrieval."""
        # Example: extract location and mission tags
        query = f"site map and SOP for location {raw_telemetry.get('location') }"
        context = retrieve_context(query)
        enriched = {"telemetry": raw_telemetry, "context": context}
        return enriched
