"""Pinecone wrapper for RAG retrieval (minimal)."""
import os
from typing import List

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")


def init_pinecone():
    # Real init: pinecone.init(api_key=..., environment=...)
    return True


def query(index_name: str, text: str, top_k: int = 5) -> List[dict]:
    # Placeholder: return an empty list for the scaffold
    return []
