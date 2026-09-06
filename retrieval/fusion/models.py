"""
Retrieval Fusion Data Models and Unified Candidate Schema.

Defines the normalized candidate structure for combining ChromaDB semantic chunks,
BM25 lexical chunks, and Neo4j graph facts into a single ranked candidate pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FusedCandidate:
    """Unified agricultural retrieval candidate representing document chunks or graph facts."""

    candidate_id: str
    source_types: list[str]  # e.g. ["vector"], ["bm25"], ["vector", "bm25"], ["graph"]
    source_count: int = 1
    chunk_id: str | None = None
    text: str | None = None
    fact: str | None = None
    subject: str | None = None
    relationship: str | None = None
    object: str | None = None
    score: float = 0.0  # Final fused relevance score
    source_scores: dict[str, float] = field(default_factory=dict)  # Raw scores
    normalized_scores: dict[str, float] = field(default_factory=dict)  # Normalized [0, 1] scores
    document_metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert candidate into a serializable dictionary matching the unified schema."""
        return {
            "candidate_id": self.candidate_id,
            "source_type": self.source_types,
            "source_count": self.source_count,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "fact": self.fact,
            "subject": self.subject,
            "relationship": self.relationship,
            "object": self.object,
            "score": round(self.score, 4),
            "source_scores": {k: round(v, 4) for k, v in self.source_scores.items()},
            "normalized_scores": {k: round(v, 4) for k, v in self.normalized_scores.items()},
            "document_metadata": self.document_metadata,
            "provenance": self.provenance,
            "metadata": self.metadata,
        }


class FusedRetrievalResponse(dict):
    """
    Structured, JSON-serializable Retrieval Fusion response container.

    Acts as a dictionary for Flask jsonify and JSON output, while supporting
    convenience property access and iteration over candidate results.
    """

    def __init__(
        self,
        available: bool = True,
        results: list[dict[str, Any]] | None = None,
        weights: dict[str, float] | None = None,
        metrics: dict[str, Any] | None = None,
        errors: dict[str, str] | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        items = results or []
        super().__init__(
            available=available,
            results=items,
            count=len(items),
            weights=weights or {},
            metrics=metrics or {},
            errors=errors or {},
            latency_ms=latency_ms,
        )

    @property
    def available(self) -> bool:
        return self["available"]

    @property
    def results(self) -> list[dict[str, Any]]:
        return self["results"]

    @property
    def count(self) -> int:
        return self["count"]

    @property
    def weights(self) -> dict[str, float]:
        return self["weights"]

    @property
    def metrics(self) -> dict[str, Any]:
        return self["metrics"]

    @property
    def errors(self) -> dict[str, str]:
        return self["errors"]

    @property
    def latency_ms(self) -> float:
        return self.get("latency_ms", 0.0)

    def __iter__(self):
        return iter(self["results"])

    def __len__(self) -> int:
        return len(self["results"])

    def __getitem__(self, item):
        if isinstance(item, int):
            return self["results"][item]
        return super().__getitem__(item)
