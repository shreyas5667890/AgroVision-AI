"""
Page-aware chunker producing deterministic chunk IDs and verified provenance metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ingestion.pdf_extractor import ExtractedDocument

logger = logging.getLogger("AgroVision.Ingestion.Chunker")

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


@dataclass
class DocumentChunk:
    """Represents a text chunk with complete provenance metadata."""

    chunk_id: str
    document_id: str
    text: str
    page_number: int
    chunk_index: int
    metadata: dict[str, Any]


def generate_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate deterministic chunk ID."""
    return f"chk_{document_id}_{chunk_index:04d}"


def chunk_extracted_document(
    extracted_doc: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Split extracted PDF pages into sliding-window text chunks.
    Preserves exact page number and builds full metadata for ChromaDB & RAG.

    Metadata fields (per pipeline specification):
        chunk_id, document_id, source_file, relative_path,
        page_number, chunk_index, document_hash

    Args:
        extracted_doc: ExtractedDocument container.
        chunk_size: Target characters per chunk.
        chunk_overlap: Overlap characters between consecutive chunks.

    Returns:
        list of DocumentChunk objects.
    """
    chunks: list[DocumentChunk] = []
    chunk_index = 0
    doc_meta = extracted_doc.inferred_metadata
    doc_hash = getattr(extracted_doc, "document_hash", "")

    for page in extracted_doc.pages:
        page_text = page.text
        if not page_text or not page_text.strip():
            continue

        start = 0
        text_len = len(page_text)
        step = max(1, chunk_size - chunk_overlap)

        while start < text_len:
            end = start + chunk_size
            chunk_content = page_text[start:end].strip()

            if chunk_content:
                cid = generate_chunk_id(extracted_doc.document_id, chunk_index)
                chunk_meta = {
                    "chunk_id": cid,
                    "document_id": extracted_doc.document_id,
                    "document_title": doc_meta.get("document_title", extracted_doc.filename),
                    "source": extracted_doc.filename,
                    "source_file": extracted_doc.filename,
                    "path": extracted_doc.relative_path,
                    "relative_path": extracted_doc.relative_path,
                    "document_hash": doc_hash,
                    "crop": doc_meta.get("crop", "unknown"),
                    "crop_name": doc_meta.get("crop_name", "Unknown"),
                    "disease": doc_meta.get("disease", "unknown"),
                    "topic": doc_meta.get("topic", "agricultural_guide"),
                    "organization": doc_meta.get("organization", "Agricultural Extension"),
                    "year": str(doc_meta.get("year", "unknown")),
                    "page": int(page.page_number),
                    "page_number": int(page.page_number),
                    "chunk": int(chunk_index),
                    "chunk_index": int(chunk_index),
                }

                chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        document_id=extracted_doc.document_id,
                        text=chunk_content,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        metadata=chunk_meta,
                    )
                )
                chunk_index += 1

            start += step

    logger.info(
        "Chunked '%s': %d chunks generated across %d pages",
        extracted_doc.filename,
        len(chunks),
        len(extracted_doc.pages),
    )
    return chunks
