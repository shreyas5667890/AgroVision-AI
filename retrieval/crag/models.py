"""
Corrective RAG (CRAG) Data Models and Response Containers for AgroVision AI.

Defines the structured representations for relevance assessments, query corrections,
evaluation traces, and final verified context results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RelevanceAssessment:
    """Multi-signal relevance evaluation of retrieved/reranked evidence."""

    score: float
    threshold: float
    relevant: bool
    signals: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "relevant": self.relevant,
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
            "reason": self.reason,
        }

    @property
    def crop_match_score(self) -> float:
        return self.signals.get("crop_match", 0.0)

    @property
    def overall_score(self) -> float:
        return self.score


@dataclass

class CRAGCorrection:
    """Details of query rewriting and corrective action."""

    performed: bool = False
    rewritten_query: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "performed": self.performed,
            "rewritten_query": self.rewritten_query,
            "reason": self.reason,
        }


@dataclass
class CRAGTraceStep:
    """Individual attempt log in the CRAG evaluation trace."""

    attempt: int
    query: str
    candidate_count: int
    relevance_score: float
    relevant: bool
    signals: dict[str, float]
    reason: str
    action: str = ""
    top_evidence_preview: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "query": self.query,
            "candidate_count": self.candidate_count,
            "relevance_score": round(self.relevance_score, 4),
            "relevant": self.relevant,
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
            "reason": self.reason,
            "action": self.action,
            "top_evidence_preview": self.top_evidence_preview,
        }



class CRAGResult(dict):
    """
    Structured, JSON-serializable Corrective RAG (CRAG) response container.

    Inherits from dict for clean Flask jsonify and API serialization,
    while providing property accessors for programmatic access.
    """

    def __init__(
        self,
        available: bool = True,
        status: str = "insufficient_evidence",
        original_query: str = "",
        effective_query: str = "",
        attempts: int = 1,
        relevance: dict[str, Any] | None = None,
        initial_candidates: list[dict[str, Any]] | None = None,
        final_evidence: list[dict[str, Any]] | None = None,
        correction: dict[str, Any] | None = None,
        trace: list[dict[str, Any]] | None = None,
        latency_ms: float = 0.0,
        errors: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            available=available,
            status=status,
            original_query=original_query,
            effective_query=effective_query,
            attempts=attempts,
            relevance=relevance or {},
            initial_candidates=initial_candidates or [],
            final_evidence=final_evidence or [],
            correction=correction or {"performed": False, "rewritten_query": None, "reason": None},
            trace=trace or [],
            latency_ms=round(latency_ms, 2),
            errors=errors or {},
        )

    @property
    def available(self) -> bool:
        return self["available"]

    @property
    def confidence_score(self) -> float:
        return float(self.get("relevance", {}).get("score", 0.0))

    @property
    def was_corrected(self) -> bool:
        return bool(self.get("correction", {}).get("performed", False))

    @property
    def rewritten_query(self) -> str | None:
        return self.get("correction", {}).get("rewritten_query")

    @property
    def status(self) -> str:
        return self["status"]


    @property
    def original_query(self) -> str:
        return self["original_query"]

    @property
    def effective_query(self) -> str:
        return self["effective_query"]

    @property
    def attempts(self) -> int:
        return self["attempts"]

    @property
    def relevance(self) -> dict[str, Any]:
        return self["relevance"]

    @property
    def initial_candidates(self) -> list[dict[str, Any]]:
        return self["initial_candidates"]

    @property
    def final_evidence(self) -> list[dict[str, Any]]:
        return self["final_evidence"]

    @property
    def correction(self) -> dict[str, Any]:
        return self["correction"]

    @property
    def trace(self) -> list[dict[str, Any]]:
        return self["trace"]

    @property
    def latency_ms(self) -> float:
        return self.get("latency_ms", 0.0)

    @property
    def errors(self) -> dict[str, str]:
        return self["errors"]

    def __iter__(self):
        return iter(self["final_evidence"])

    def __len__(self) -> int:
        return len(self["final_evidence"])

    def __getitem__(self, item):
        if isinstance(item, int):
            return self["final_evidence"][item]
        return super().__getitem__(item)
