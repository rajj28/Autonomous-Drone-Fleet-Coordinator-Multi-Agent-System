"""Local vector store for RAG retrieval.

Uses TF-IDF + cosine similarity over an in-memory document set so the
demo runs fully offline with no API keys required. Swap `query()` for a
real Pinecone client (see PINECONE_API_KEY below) for production use —
the call signature is unchanged either way.
"""
import os
from typing import List, Dict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")

# Seed "site SOP / mission playbook" documents. In production these would
# be chunked site maps and SOP PDFs embedded into Pinecone.
_DOCUMENTS: List[Dict[str, str]] = [
    {
        "id": "sop-solar-perimeter",
        "text": (
            "Solar farm perimeter patrol SOP: fly boundary fence line at 30m "
            "altitude, flag any breach, intrusion, or panel damage. Escalate "
            "to human operator immediately if a person is detected inside "
            "the fenced perimeter."
        ),
    },
    {
        "id": "sop-battery-safety",
        "text": (
            "Battery safety protocol: if drone battery falls below 20 percent, "
            "abort current mission, return to nearest dock, and do not attempt "
            "a new waypoint. Battery below 10 percent requires immediate human "
            "confirmation before any further movement."
        ),
    },
    {
        "id": "sop-thermal-anomaly",
        "text": (
            "Thermal anomaly response: an inverter or panel reading more than "
            "15C above the site baseline should be logged as a potential "
            "fault and flagged for inspection team review, not auto-resolved."
        ),
    },
    {
        "id": "sop-routine-inspection",
        "text": (
            "Routine equipment inspection: capture RGB and thermal imagery of "
            "each asset on the scheduled route, log timestamp and GPS "
            "coordinates, no human review required for nominal readings."
        ),
    },
    {
        "id": "sop-restricted-zone",
        "text": (
            "Restricted zone protocol: any mission routed within 50m of a "
            "designated no-fly or restricted zone requires explicit human "
            "sign-off before dispatch, regardless of mission priority."
        ),
    },
]

_vectorizer = TfidfVectorizer(stop_words="english")
_doc_matrix = _vectorizer.fit_transform([d["text"] for d in _DOCUMENTS])


def init_pinecone():
    """Placeholder for real `pinecone.init(api_key=..., environment=...)`.

    Not called by the local demo path; kept so the production swap is a
    one-line change in rag.py rather than a rewrite.
    """
    return PINECONE_API_KEY is not None


def query(index_name: str, text: str, top_k: int = 3) -> List[dict]:
    """Return the top_k most relevant seeded SOP documents for `text`.

    Real deployment: replace this body with a Pinecone `index.query(...)`
    call against embeddings from `text-embedding-3-small`. The RAG layer
    above doesn't need to change.
    """
    query_vec = _vectorizer.transform([text])
    scores = cosine_similarity(query_vec, _doc_matrix)[0]
    ranked = sorted(zip(_DOCUMENTS, scores), key=lambda pair: pair[1], reverse=True)
    return [
        {"id": doc["id"], "text": doc["text"], "score": float(score)}
        for doc, score in ranked[:top_k]
        if score > 0
    ]
