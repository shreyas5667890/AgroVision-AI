"""
Knowledge Base PDF Ingestion Pipeline for AgroVision AI.
Maintains backward compatibility while delegating to the unified ingestion engine.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ingestion.chunker import chunk_extracted_document, generate_chunk_id
from ingestion.pdf_extractor import PDFExtractor, infer_document_metadata
from ingestion.pipeline import KnowledgeBaseIngestionPipeline
from ingestion.scanner import generate_document_id

# ==========================================
# Configuration Constants
# ==========================================
KNOWLEDGE_BASE = "data/knowledge_base"
VECTOR_DB = "vector_db"
COLLECTION_NAME = "agricultural_knowledge"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 100


def compute_document_id(file_bytes: bytes) -> str:
    """Generate deterministic document ID from content SHA-256."""
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    return generate_document_id(sha256)


def compute_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate deterministic chunk ID from document ID and chunk sequence."""
    return generate_chunk_id(document_id, chunk_index)


def resolve_metadata(pdf_path: Path, file_bytes: bytes) -> dict[str, str]:
    """Resolve metadata dynamically from document path and header text."""
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    doc_id = generate_document_id(sha256)
    extractor = PDFExtractor(enable_ocr=False)
    extracted = extractor.extract_document(pdf_path, pdf_path.name, doc_id)
    return {k: str(v) for k, v in extracted.inferred_metadata.items()}


def extract_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], int]:
    """
    Extract text page by page and generate overlapping chunks with 1-indexed page numbers.
    """
    file_bytes = pdf_path.read_bytes()
    doc_id = compute_document_id(file_bytes)
    extractor = PDFExtractor(enable_ocr=True)
    extracted = extractor.extract_document(pdf_path, pdf_path.name, doc_id)
    chunks = chunk_extracted_document(extracted, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    formatted = [
        {
            "text": c.text,
            "page": c.page_number,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]
    return formatted, extracted.total_pages


def run_ingestion(
    knowledge_base_dir: str = KNOWLEDGE_BASE,
    vector_db_path: str = VECTOR_DB,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Execute complete, idempotent PDF ingestion pipeline."""
    pipeline = KnowledgeBaseIngestionPipeline(
        kb_dir=knowledge_base_dir,
        vector_db_path=vector_db_path,
    )
    report = pipeline.run()
    return {
        "documents_discovered": report.discovered_count,
        "unique_documents": report.new_count + report.unchanged_count + report.modified_count,
        "duplicate_documents": report.duplicate_count,
        "documents_processed": len(report.document_results),
        "pages_processed": sum(r.page_count for r in report.document_results),
        "total_chunks_generated": report.chroma_chunks_inserted,
        "chunks_skipped": report.unchanged_count,
        "chunks_inserted": report.chroma_chunks_inserted,
        "count_before": report.chroma_total_count - report.chroma_chunks_inserted,
        "count_after": report.chroma_total_count,
    }


if __name__ == "__main__":
    from ingest_knowledge_base import main
    main()