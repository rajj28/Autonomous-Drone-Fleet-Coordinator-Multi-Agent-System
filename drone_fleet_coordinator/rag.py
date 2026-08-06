"""RAG pipeline: ground agent queries against site SOPs / mission docs."""
from typing import List, Dict
from .vectorstore import query


def retrieve_context(query_text: str, top_k: int = 3) -> List[Dict]:
    """Retrieve the most relevant SOP/site-context documents for a query."""
    return query(index_name="default", text=query_text, top_k=top_k)
