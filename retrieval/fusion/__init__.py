"""
Retrieval Fusion Package.

Combines ChromaDB vector search, BM25 keyword search, and Neo4j Graph RAG
into a single normalized, deduplicated, and weighted candidate pool.
"""

from retrieval.fusion.fusion import RetrievalFusion
from retrieval.fusion.models import FusedCandidate, FusedRetrievalResponse
from retrieval.fusion.normalizer import distance_to_similarity
from retrieval.fusion.scorer import normalize_weights

__all__ = [
    "RetrievalFusion",
    "FusedCandidate",
    "FusedRetrievalResponse",
    "normalize_weights",
    "distance_to_similarity",
]
