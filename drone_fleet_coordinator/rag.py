"""RAG pipeline: ground queries against Pinecone and LLM(s)."""
from typing import List
from .vectorstore import query


def retrieve_context(query_text: str, top_k: int = 5) -> List[dict]:
    # Retrieve nearest vectors (site maps, SOPs, etc.)
    hits = query(index_name="default", text=query_text, top_k=top_k)
    # In a full system, call an LLM to synthesize the retrieved docs
    return hits
