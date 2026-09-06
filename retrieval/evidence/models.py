"""
Evidence Validation Data Models and Response Containers for AgroVision AI.

Defines the structured representations for validated evidence items, conflict records,
duplicate records, validation summaries, and the top-level VerifiedContext container.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ValidatedEvidenceItem:
    """
    Standardized, verified agricultural evidence candidate item.

    Represents a document chunk or knowledge graph fact that has passed
    through explicit deterministic validation rules.
    """

    candidate_id: str
    content: str
    verified: bool
    relevance_score: float
    source_type: list[str]
    source: str
    chunk_id: str | None = None
    document_id: str | None = None
    page: int | None = None
    retrieval_score: float = 0.0
    reranker_score: float = 0.0
    potential_conflict: bool = False
    graph_document_agreement: bool = False
    validation_reasons: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a standardized JSON-serializable dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "verified": self.verified,
            "relevance_score": round(self.relevance_score, 4),
            "retrieval_score": round(self.retrieval_score, 4),
            "reranker_score": round(self.reranker_score, 4),
            "source_type": self.source_type,
            "source": self.source,
            "document_id": self.document_id,
            "page": self.page,
            "potential_conflict": self.potential_conflict,
            "graph_document_agreement": self.graph_document_agreement,
            "validation_reasons": self.validation_reasons,
            "provenance": self.provenance,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ValidatedEvidenceItem:
        """Instantiate from candidate dictionary."""
        return cls(
            candidate_id=data.get("candidate_id", ""),
            chunk_id=data.get("chunk_id"),
            content=data.get("content") or data.get("text") or data.get("fact") or "",
            verified=bool(data.get("verified", False)),
            relevance_score=float(data.get("relevance_score", 0.0)),
            retrieval_score=float(data.get("retrieval_score", 0.0)),
            reranker_score=float(data.get("reranker_score", 0.0)),
            source_type=data.get("source_type", []) if isinstance(data.get("source_type"), list) else [data.get("source_type", "unknown")],
            source=data.get("source") or data.get("provenance", {}).get("source") or "unknown",
            document_id=data.get("document_id") or data.get("metadata", {}).get("document_id") or data.get("provenance", {}).get("document_id"),
            page=data.get("page") or data.get("metadata", {}).get("page") or data.get("provenance", {}).get("page"),
            potential_conflict=bool(data.get("potential_conflict", False)),
            graph_document_agreement=bool(data.get("graph_document_agreement", False)),
            validation_reasons=list(data.get("validation_reasons") or []),
            provenance=dict(data.get("provenance") or {}),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ConflictRecord:
    """Structured record of potential conflict or disagreement between evidence items."""

    conflict_type: str
    evidence_ids: list[str]
    reason: str
    potential_conflict: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "potential_conflict": self.potential_conflict,
            "conflict_type": self.conflict_type,
            "evidence_ids": self.evidence_ids,
            "reason": self.reason,
            "details": self.details,
        }


@dataclass
class DuplicateRecord:
    """Record of duplicate or multi-source redundant evidence candidate."""

    duplicate_id: str
    original_id: str
    duplicate_type: str
    source_types: list[str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "duplicate_id": self.duplicate_id,
            "original_id": self.original_id,
            "duplicate_type": self.duplicate_type,
            "source_types": self.source_types,
            "reason": self.reason,
        }


@dataclass
class ValidationSummary:
    """Summary counts of the evidence validation run."""

    total_candidates: int = 0
    verified_count: int = 0
    rejected_count: int = 0
    conflict_count: int = 0
    duplicate_count: int = 0
    agreement_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total_candidates,
            "verified": self.verified_count,
            "rejected": self.rejected_count,
            "conflicted": self.conflict_count,
            "duplicates": self.duplicate_count,
            "agreements": self.agreement_count,
        }


class VerifiedContext(dict):
    """
    Structured, JSON-serializable output of the Evidence Validation layer.

    Acts as a dictionary for clean Flask jsonify and JSON serialization,
    while providing property accessors for programmatic access.
    """

    def __init__(
        self,
        status: str = "insufficient_evidence",
        query: str = "",
        effective_query: str = "",
        crag_status: str = "",
        crag_confidence: float = 0.0,
        verified_evidence: list[dict[str, Any]] | None = None,
        rejected_evidence: list[dict[str, Any]] | None = None,
        conflicts: list[dict[str, Any]] | None = None,
        duplicates: list[dict[str, Any]] | None = None,
        validation_summary: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        errors: dict[str, str] | None = None,
        available: bool = True,
    ) -> None:
        v_evidence = verified_evidence or []
        r_evidence = rejected_evidence or []
        c_list = conflicts or []
        d_list = duplicates or []

        super().__init__(
            available=available,
            status=status,
            query=query,
            effective_query=effective_query,
            crag_status=crag_status,
            crag_confidence=round(crag_confidence, 4),
            verified_evidence=v_evidence,
            rejected_evidence=r_evidence,
            conflicts=c_list,
            duplicates=d_list,
            validation_summary=validation_summary or {
                "total": len(v_evidence) + len(r_evidence),
                "verified": len(v_evidence),
                "rejected": len(r_evidence),
                "conflicted": len(c_list),
                "duplicates": len(d_list),
            },
            provenance=provenance or {},
            latency_ms=round(latency_ms, 2),
            errors=errors or {},
        )

    @property
    def available(self) -> bool:
        return self["available"]

    @property
    def status(self) -> str:
        return self["status"]

    @property
    def query(self) -> str:
        return self["query"]

    @property
    def effective_query(self) -> str:
        return self["effective_query"]

    @property
    def crag_status(self) -> str:
        return self["crag_status"]

    @property
    def crag_confidence(self) -> float:
        return self["crag_confidence"]

    @property
    def verified_evidence(self) -> list[dict[str, Any]]:
        return self["verified_evidence"]

    @property
    def rejected_evidence(self) -> list[dict[str, Any]]:
        return self["rejected_evidence"]

    @property
    def conflicts(self) -> list[dict[str, Any]]:
        return self["conflicts"]

    @property
    def duplicates(self) -> list[dict[str, Any]]:
        return self["duplicates"]

    @property
    def validation_summary(self) -> dict[str, Any]:
        return self["validation_summary"]

    @property
    def latency_ms(self) -> float:
        return self.get("latency_ms", 0.0)

    @property
    def errors(self) -> dict[str, str]:
        return self["errors"]

    def __iter__(self):
        return iter(self["verified_evidence"])

    def __len__(self) -> int:
        return len(self["verified_evidence"])

    def __getitem__(self, item):
        if isinstance(item, int):
            return self["verified_evidence"][item]
        return super().__getitem__(item)

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation for serialization."""
        return dict(self)
