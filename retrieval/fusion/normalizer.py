"""
Candidate Normalizer for Retrieval Fusion.

Transforms heterogeneous candidates from ChromaDB (vector), BM25 (lexical),
and Neo4j (graph) into standardized candidate dictionaries with unified
provenance and document metadata.
"""

from __future__ import annotations

from typing import Any


def distance_to_similarity(distance: float | int | None) -> float:
    """
    Monotonically convert ChromaDB vector distance into a similarity score.

    Uses smooth inverse scaling: similarity = 1.0 / (1.0 + max(0.0, distance)).
    Ensures distance=0 maps to 1.0, and larger distances decay smoothly toward 0.
    """
    if distance is None:
        return 0.5
    try:
        d = max(0.0, float(distance))
        return 1.0 / (1.0 + d)
    except (TypeError, ValueError):
        return 0.5


def normalize_vector_candidate(chunk: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw ChromaDB chunk into an intermediate candidate structure."""
    chunk_id = chunk.get("chunk_id") or chunk.get("id") or ""
    text = chunk.get("text") or chunk.get("document") or ""
    meta = chunk.get("metadata") or {}
    distance = chunk.get("distance")
    raw_sim = distance_to_similarity(distance)

    doc_meta = {
        "document_id": meta.get("document_id"),
        "document_title": meta.get("document_title") or meta.get("title"),
        "source": meta.get("source"),
        "organization": meta.get("organization"),
        "year": meta.get("year"),
        "page": meta.get("page"),
        "crop": meta.get("crop"),
        "disease": meta.get("disease"),
        "topic": meta.get("topic") or meta.get("category"),
    }

    provenance = {
        "document_id": meta.get("document_id"),
        "source": meta.get("source"),
        "page": meta.get("page"),
        "organization": meta.get("organization"),
        "raw_evidence": text[:200].strip() if text else "",
    }

    return {
        "candidate_id": chunk_id,
        "source_type": "vector",
        "chunk_id": chunk_id,
        "text": text,
        "fact": None,
        "subject": None,
        "relationship": None,
        "object": None,
        "raw_score": raw_sim,
        "raw_distance": distance,
        "document_metadata": doc_meta,
        "provenance": provenance,
        "metadata": meta,
    }


def normalize_bm25_candidate(chunk: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw BM25 chunk into an intermediate candidate structure."""
    chunk_id = chunk.get("chunk_id") or ""
    text = chunk.get("text") or ""
    meta = chunk.get("metadata") or {}
    score = max(0.0, float(chunk.get("bm25_score", 0.0)))

    doc_meta = {
        "document_id": chunk.get("document_id") or meta.get("document_id"),
        "document_title": meta.get("document_title") or meta.get("title"),
        "source": meta.get("source"),
        "organization": meta.get("organization"),
        "year": meta.get("year"),
        "page": meta.get("page"),
        "crop": meta.get("crop"),
        "disease": meta.get("disease"),
        "topic": meta.get("topic") or meta.get("category"),
    }

    provenance = {
        "document_id": chunk.get("document_id") or meta.get("document_id"),
        "source": meta.get("source"),
        "page": meta.get("page"),
        "organization": meta.get("organization"),
        "raw_evidence": text[:200].strip() if text else "",
    }

    return {
        "candidate_id": chunk_id,
        "source_type": "bm25",
        "chunk_id": chunk_id,
        "text": text,
        "fact": None,
        "subject": None,
        "relationship": None,
        "object": None,
        "raw_score": score,
        "document_metadata": doc_meta,
        "provenance": provenance,
        "metadata": meta,
    }


def normalize_graph_candidate(fact: dict[str, Any], rank_idx: int = 0) -> dict[str, Any]:
    """Normalize a raw Neo4j Graph RAG fact into an intermediate candidate structure."""
    subject = fact.get("subject") or ""
    relationship = fact.get("relationship") or ""
    target_obj = fact.get("object") or ""
    fact_text = f"{subject} {relationship} {target_obj}".strip()

    prov = fact.get("provenance") or {}
    meta = fact.get("metadata") or {}
    doc_id = prov.get("document_id") or ""
    page = prov.get("page")
    page_str = str(page) if page is not None else "0"

    # Deterministic candidate ID for graph fact
    candidate_id = f"graph_{subject.lower()}_{relationship.lower()}_{target_obj.lower()}_{page_str}"
    candidate_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in candidate_id)

    doc_meta = {
        "document_id": doc_id,
        "source": prov.get("source") or fact.get("source", ""),
        "organization": prov.get("organization", ""),
        "page": page,
        "crop": subject if relationship == "HAS_DISEASE" else None,
        "disease": target_obj if relationship == "HAS_DISEASE" else subject,
    }

    provenance = {
        "document_id": doc_id,
        "source": prov.get("source") or fact.get("source", ""),
        "page": page,
        "organization": prov.get("organization", ""),
        "raw_evidence": prov.get("raw_evidence") or prov.get("evidence", ""),
    }

    return {
        "candidate_id": candidate_id,
        "source_type": "graph",
        "chunk_id": None,
        "text": None,
        "fact": fact_text,
        "subject": subject,
        "relationship": relationship,
        "object": target_obj,
        "rank_index": rank_idx,
        "document_metadata": doc_meta,
        "provenance": provenance,
        "metadata": meta,
    }
