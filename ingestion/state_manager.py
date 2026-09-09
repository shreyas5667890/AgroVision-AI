"""
Persistent state and manifest manager for AgroVision knowledge-base ingestion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingestion.scanner import ScannedDocument

logger = logging.getLogger("AgroVision.Ingestion.State")

DEFAULT_MANIFEST_PATH = Path("vector_db/ingestion_manifest.json")
MANIFEST_SCHEMA_VERSION = "1.0"


@dataclass
class DocumentChangeSet:
    """Categorized document changes against existing state manifest."""

    new_docs: list[ScannedDocument] = field(default_factory=list)
    modified_docs: list[ScannedDocument] = field(default_factory=list)
    unchanged_docs: list[ScannedDocument] = field(default_factory=list)
    deleted_docs: list[dict[str, Any]] = field(default_factory=list)
    duplicate_docs: list[ScannedDocument] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.new_docs or self.modified_docs or self.deleted_docs)

    @property
    def total_active(self) -> int:
        return len(self.new_docs) + len(self.modified_docs) + len(self.unchanged_docs)


class IngestionStateManager:
    """Manages reading, diffing, and committing the ingestion manifest JSON."""

    def __init__(self, manifest_path: Path | str = DEFAULT_MANIFEST_PATH) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest_data: dict[str, Any] = self._load_manifest()

    def _load_manifest(self) -> dict[str, Any]:
        """Load manifest from disk or initialize empty."""
        if not self.manifest_path.exists():
            return {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "last_updated": None,
                "total_documents": 0,
                "total_chunks": 0,
                "documents": {},
            }
        try:
            with self.manifest_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict) or "documents" not in data:
                    raise ValueError("Malformed manifest format")
                return data
        except Exception as exc:
            logger.warning("Failed to load ingestion manifest from '%s': %s", self.manifest_path, exc)
            return {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "last_updated": None,
                "total_documents": 0,
                "total_chunks": 0,
                "documents": {},
            }

    def compute_changes(
        self,
        scanned_unique: list[ScannedDocument],
        scanned_duplicates: list[ScannedDocument],
        force: bool = False,
    ) -> DocumentChangeSet:
        """
        Compare scanned documents against the persistent manifest.

        Args:
            scanned_unique: List of unique ScannedDocument objects.
            scanned_duplicates: List of duplicate ScannedDocument objects.
            force: If True, treat all existing documents as modified to force re-indexing.

        Returns:
            DocumentChangeSet: Categorized delta of documents.
        """
        existing_docs = self.manifest_data.get("documents", {})
        scanned_by_rel_path = {doc.relative_path: doc for doc in scanned_unique}

        changes = DocumentChangeSet(duplicate_docs=list(scanned_duplicates))

        # Check scanned files against manifest
        for rel_path, doc in scanned_by_rel_path.items():
            if rel_path not in existing_docs or force:
                changes.new_docs.append(doc)
            else:
                existing_entry = existing_docs[rel_path]
                # Compare content SHA-256
                if existing_entry.get("sha256") != doc.sha256_hash:
                    changes.modified_docs.append(doc)
                else:
                    changes.unchanged_docs.append(doc)

        # Detect deleted files (in manifest, but no longer on disk)
        for rel_path, entry in existing_docs.items():
            if rel_path not in scanned_by_rel_path:
                deleted_record = dict(entry)
                deleted_record["relative_path"] = rel_path
                changes.deleted_docs.append(deleted_record)

        logger.info(
            "Change detection: %d new, %d modified, %d unchanged, %d deleted, %d duplicates",
            len(changes.new_docs),
            len(changes.modified_docs),
            len(changes.unchanged_docs),
            len(changes.deleted_docs),
            len(changes.duplicate_docs),
        )
        return changes

    def update_document_entry(
        self,
        doc: ScannedDocument,
        page_count: int,
        chunk_count: int,
        status: str = "indexed",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update or insert a document record in manifest memory."""
        now_iso = datetime.now(timezone.utc).isoformat()
        docs_dict = self.manifest_data.setdefault("documents", {})
        docs_dict[doc.relative_path] = {
            "document_id": doc.document_id,
            "filename": doc.filename,
            "relative_path": doc.relative_path,
            "sha256": doc.sha256_hash,
            "md5": doc.md5_hash,
            "file_size": doc.file_size_bytes,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "status": status,
            "last_ingested": now_iso,
            "metadata": metadata or {},
        }

    def remove_document_entry(self, relative_path: str) -> None:
        """Remove a deleted document record from manifest memory."""
        docs_dict = self.manifest_data.setdefault("documents", {})
        docs_dict.pop(relative_path, None)

    def save_manifest(self) -> None:
        """Persist updated manifest to disk."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        docs = self.manifest_data.get("documents", {})

        total_chunks = sum(int(d.get("chunk_count", 0)) for d in docs.values())

        payload = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "last_updated": now_iso,
            "total_documents": len(docs),
            "total_chunks": total_chunks,
            "documents": docs,
        }
        self.manifest_data = payload

        temp_file = self.manifest_path.with_suffix(".tmp")
        with temp_file.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        temp_file.replace(self.manifest_path)
        logger.info("Saved ingestion manifest to '%s' (%d documents)", self.manifest_path, len(docs))

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        """Look up document record by canonical doc_id."""
        for entry in self.manifest_data.get("documents", {}).values():
            if entry.get("document_id") == doc_id:
                return entry
        return None

    def get_all_document_ids(self) -> set[str]:
        """Return set of all indexed document IDs in manifest."""
        return {
            entry.get("document_id")
            for entry in self.manifest_data.get("documents", {}).values()
            if entry.get("document_id")
        }
