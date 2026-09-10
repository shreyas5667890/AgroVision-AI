"""
Ingestion report and terminal presentation formatter for AgroVision AI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class DocumentProcessResult:
    """Per-document processing telemetry."""

    filename: str
    document_id: str
    relative_path: str
    status: str  # 'NEW', 'MODIFIED', 'UNCHANGED', 'DELETED', 'FAILED'
    page_count: int = 0
    chunk_count: int = 0
    extracted_chars: int = 0
    entities_extracted: int = 0
    relationships_extracted: int = 0
    entities_accepted: int = 0
    relationships_accepted: int = 0
    error_message: str | None = None


@dataclass
class IngestionReport:
    """Complete summary of an ingestion pipeline run."""

    start_time: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    end_time: str = ""
    duration_seconds: float = 0.0
    dry_run: bool = False

    discovered_count: int = 0
    new_count: int = 0
    modified_count: int = 0
    unchanged_count: int = 0
    deleted_count: int = 0
    duplicate_count: int = 0
    failed_count: int = 0

    chroma_chunks_inserted: int = 0
    chroma_chunks_deleted: int = 0
    chroma_total_count: int = 0

    bm25_status: str = "skipped"
    bm25_total_chunks: int = 0

    neo4j_nodes_merged: int = 0
    neo4j_relationships_merged: int = 0
    neo4j_total_nodes: int = 0
    neo4j_total_relationships: int = 0
    neo4j_is_live: bool = False

    document_results: list[DocumentProcessResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_success(self) -> bool:
        return self.failed_count == 0 and len(self.errors) == 0

    def format_terminal_summary(self) -> str:
        """Format clean, structured terminal output."""
        lines = [
            "=========================================",
            "  AgroVision Knowledge Base Ingestion   ",
            "=========================================",
        ]

        if self.dry_run:
            lines.append("MODE: [DRY RUN - No databases modified]")

        lines.extend([
            f"Discovered PDFs: {self.discovered_count}",
            "",
            "CHANGE SUMMARY",
            "--------------",
            f"  - New Documents:       {self.new_count}",
            f"  - Modified Documents:  {self.modified_count}",
            f"  - Unchanged Documents: {self.unchanged_count}",
            f"  - Deleted Documents:   {self.deleted_count}",
            f"  - Duplicate Documents: {self.duplicate_count}",
            f"  - Failed Documents:    {self.failed_count}",
            "",
        ])

        if self.document_results:
            lines.append("PROCESSED DOCUMENTS")
            lines.append("-------------------")
            for res in self.document_results:
                if res.status == "FAILED":
                    lines.append(f"  [FAILED] {res.filename}: {res.error_message}")
                elif res.status in ("NEW", "MODIFIED"):
                    lines.append(
                        f"  [{res.status}] {res.filename} ({res.page_count} pages, {res.chunk_count} chunks, "
                        f"{res.entities_accepted} graph entities, {res.relationships_accepted} relationships)"
                    )
            lines.append("")

        lines.extend([
            "DATABASE SYNCHRONIZATION",
            "------------------------",
            f"  ChromaDB: {self.chroma_chunks_inserted} inserted, {self.chroma_chunks_deleted} deleted (Total: {self.chroma_total_count})",
            f"  BM25:     Status={self.bm25_status}, Total Chunks={self.bm25_total_chunks}",
            f"  Neo4j:    {self.neo4j_nodes_merged} nodes merged, {self.neo4j_relationships_merged} rels merged "
            f"(Total: {self.neo4j_total_nodes} nodes, {self.neo4j_total_relationships} rels, Live={self.neo4j_is_live})",
            "",
            "STATUS: " + ("SUCCESS" if self.is_success else "COMPLETED WITH ERRORS"),
            f"Duration: {self.duration_seconds:.2f}s",
            "=========================================",
        ])

        return "\n".join(lines)
