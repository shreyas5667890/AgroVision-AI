"""
Document discovery, SHA-256 fingerprinting, and duplicate detection for AgroVision.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("AgroVision.Ingestion.Scanner")


@dataclass
class ScannedDocument:
    """Represents a discovered PDF file in the knowledge base."""

    path: Path
    relative_path: str
    filename: str
    sha256_hash: str
    md5_hash: str
    file_size_bytes: int
    modified_time: float
    document_id: str
    is_duplicate: bool = False
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "relative_path": self.relative_path,
            "sha256": self.sha256_hash,
            "md5": self.md5_hash,
            "file_size": self.file_size_bytes,
            "modified_time": self.modified_time,
            "is_duplicate": self.is_duplicate,
            "duplicate_of": self.duplicate_of,
        }


def compute_file_hashes(file_path: Path) -> tuple[str, str]:
    """Compute SHA-256 and MD5 hashes of file bytes."""
    file_bytes = file_path.read_bytes()
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    md5 = hashlib.md5(file_bytes).hexdigest()
    return sha256, md5


def generate_document_id(sha256_hash: str) -> str:
    """Generate deterministic document ID from SHA-256 prefix."""
    return f"doc_{sha256_hash[:16]}"


def scan_knowledge_base(
    kb_dir: Path | str,
    target_path: Path | str | None = None,
) -> tuple[list[ScannedDocument], list[ScannedDocument]]:
    """
    Recursively scan knowledge base directory for PDF files.

    Args:
        kb_dir: Root knowledge base directory (e.g. data/knowledge_base).
        target_path: Optional single target PDF to scan.

    Returns:
        tuple of (unique_documents, duplicate_documents)
    """
    kb_path = Path(kb_dir).resolve()
    if not kb_path.exists():
        logger.warning("Knowledge base directory does not exist: %s", kb_path)
        return [], []

    if target_path:
        target_file = Path(target_path).resolve()
        if not target_file.exists() or target_file.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"Target PDF file not found: {target_file}")
        pdf_paths = [target_file]
    else:
        pdf_paths = sorted(kb_path.glob("**/*.pdf"))

    seen_hashes: dict[str, ScannedDocument] = {}
    unique_docs: list[ScannedDocument] = []
    duplicate_docs: list[ScannedDocument] = []

    for pdf in pdf_paths:
        try:
            stat = pdf.stat()
            sha256, md5 = compute_file_hashes(pdf)
            doc_id = generate_document_id(sha256)

            try:
                rel_path = pdf.relative_to(kb_path).as_posix()
            except ValueError:
                rel_path = pdf.name

            scanned = ScannedDocument(
                path=pdf,
                relative_path=rel_path,
                filename=pdf.name,
                sha256_hash=sha256,
                md5_hash=md5,
                file_size_bytes=stat.st_size,
                modified_time=stat.st_mtime,
                document_id=doc_id,
            )

            if sha256 in seen_hashes:
                scanned.is_duplicate = True
                scanned.duplicate_of = seen_hashes[sha256].relative_path
                duplicate_docs.append(scanned)
                logger.info(
                    "Duplicate PDF detected: '%s' matches '%s'",
                    scanned.relative_path,
                    scanned.duplicate_of,
                )
            else:
                seen_hashes[sha256] = scanned
                unique_docs.append(scanned)

        except Exception as exc:
            logger.error("Failed to scan PDF file '%s': %s", pdf, exc)

    logger.info(
        "Scanned %d PDFs: %d unique, %d duplicate",
        len(pdf_paths),
        len(unique_docs),
        len(duplicate_docs),
    )
    return unique_docs, duplicate_docs
