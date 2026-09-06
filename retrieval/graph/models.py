"""
Graph RAG Data Models and Normalized Evidence Definitions.

Guarantees that raw Neo4j records, nodes, relationships, and driver objects
are never leaked outside the graph retrieval layer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GraphEvidence:
    """Normalized agricultural graph fact returned by Graph RAG retrieval."""

    type: str = "graph_fact"
    subject: str = ""
    relationship: str = ""
    object: str = ""
    source: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to serializable dictionary matching project conventions."""
        # Ensure provenance contains standard expected keys
        prov = {
            "document_id": self.provenance.get("document_id"),
            "source": self.provenance.get("source") or self.source,
            "page": self.provenance.get("page"),
            "organization": self.provenance.get("organization"),
            "raw_evidence": self.provenance.get("raw_evidence") or self.provenance.get("evidence", ""),
        }
        res: dict[str, Any] = {
            "type": self.type,
            "subject": self.subject,
            "relationship": self.relationship,
            "object": self.object,
            "source": self.source or prov["source"] or "",
            "provenance": prov,
        }
        if self.metadata:
            res["metadata"] = self.metadata
        return res

    def dedup_key(self) -> tuple[str, str, str, str | None, int | None]:
        """Generate logical identity for deduplication."""
        doc_id = self.provenance.get("document_id")
        page = self.provenance.get("page")
        return (
            self.subject.strip().lower(),
            self.relationship.strip().upper(),
            self.object.strip().lower(),
            doc_id,
            page,
        )


class GraphRAGResponse(dict):
    """
    Structured, JSON-serializable Graph RAG response container.

    Acts as a dictionary for API/JSON compatibility, while supporting
    convenience property access and iteration over results.
    """

    def __init__(
        self,
        available: bool = True,
        results: list[dict[str, Any]] | None = None,
        error: str | None = None,
        query_plan: list[str] | None = None,
        query_summary: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        items = results or []
        super().__init__(
            available=available,
            results=items,
            count=len(items),
            error=error,
            query_plan=query_plan or [],
            query_summary=query_summary or {},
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
    def error(self) -> str | None:
        return self["error"]

    @property
    def query_plan(self) -> list[str]:
        return self["query_plan"]

    def __iter__(self):
        return iter(self["results"])

    def __len__(self) -> int:
        return len(self["results"])

    def __getitem__(self, item):
        if isinstance(item, int):
            return self["results"][item]
        return super().__getitem__(item)
