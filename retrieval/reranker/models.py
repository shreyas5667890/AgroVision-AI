"""
Reranker Data Models and Candidate Schema for AgroVision AI.

Defines the normalized candidate structure and serializable response container
for the Cross-Encoder Reranker layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RerankedCandidate:
    """Reranked candidate representing a document chunk or graph fact scored by Cross-Encoder."""

    rank: int
    candidate_id: str
    text: str
    source_type: list[str]
    source_count: int
    retrieval_score: float
    reranker_score: float
    chunk_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a standardized JSON-serializable dictionary."""
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_type": self.source_type,
            "source_count": self.source_count,
            "retrieval_score": round(self.retrieval_score, 4),
            "reranker_score": round(self.reranker_score, 4),
            "metadata": self.metadata,
        }


class RerankedRetrievalResponse(dict):
    """
    Structured, JSON-serializable Cross-Encoder Reranking response container.

    Inherits from dict for seamless Flask jsonify and JSON output, while providing
    property accessors and iteration over candidates.
    """

    def __init__(
        self,
        available: bool = True,
        results: list[dict[str, Any]] | None = None,
        candidate_k: int = 20,
        final_k: int = 5,
        candidates_received: int = 0,
        candidates_scored: int = 0,
        candidates_skipped: int = 0,
        latency_ms: float = 0.0,
        model: str = "",
        device: str = "",
        errors: dict[str, str] | None = None,
    ) -> None:
        items = results or []
        super().__init__(
            available=available,
            results=items,
            count=len(items),
            candidate_k=candidate_k,
            final_k=final_k,
            candidates_received=candidates_received,
            candidates_scored=candidates_scored,
            candidates_skipped=candidates_skipped,
            latency_ms=latency_ms,
            model=model,
            device=device,
            errors=errors or {},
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
    def candidate_k(self) -> int:
        return self["candidate_k"]

    @property
    def final_k(self) -> int:
        return self["final_k"]

    @property
    def candidates_received(self) -> int:
        return self["candidates_received"]

    @property
    def candidates_scored(self) -> int:
        return self["candidates_scored"]

    @property
    def candidates_skipped(self) -> int:
        return self["candidates_skipped"]

    @property
    def latency_ms(self) -> float:
        return self.get("latency_ms", 0.0)

    @property
    def model(self) -> str:
        return self["model"]

    @property
    def device(self) -> str:
        return self["device"]

    @property
    def errors(self) -> dict[str, str]:
        return self["errors"]

    def __iter__(self):
        return iter(self["results"])

    def __len__(self) -> int:
        return len(self["results"])

    def __getitem__(self, item):
        if isinstance(item, int):
            return self["results"][item]
        return super().__getitem__(item)
