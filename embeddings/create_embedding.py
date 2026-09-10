"""
Knowledge Base PDF Ingestion Pipeline for AgroVision AI.
Maintains backward compatibility while delegating to the unified ingestion engine.
"""

from __future__ import annotations

import gc
import hashlib
import threading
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

# ==========================================
# Shared / Lazy Singleton Embedding Model
# ==========================================
# Prevents the duplicate-VRAM problem where ChromaSynchronizer and RAGService
# would each load their own separate copy of all-MiniLM-L6-v2 (~90MB each).
# Thread-safe lazy initialization with explicit device resolution.
_embedding_model_instance = None
_embedding_model_device: str | None = None
_embedding_model_lock = threading.Lock()


def _resolve_embedding_device(requested_device: str | None = None) -> str:
    """Resolve embedding device with safe fallbacks. Never raises."""
    from config import DEFAULT_EMBEDDING_DEVICE, is_cuda_available

    dev = (requested_device or DEFAULT_EMBEDDING_DEVICE or "").strip().lower()
    if not dev or dev == "auto":
        dev = DEFAULT_EMBEDDING_DEVICE or "cpu"
    if dev.startswith("cuda"):
        if not is_cuda_available():
            dev = "cpu"
    return dev


def get_embedding_model(
    requested_device: str | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
):
    """
    Return the shared SentenceTransformer embedding model singleton.

    Parameters
    ----------
    requested_device : optional device string override
        If not given, the centralized DEFAULT_EMBEDDING_DEVICE is used.
    model_name : override model name (should normally be the default all-MiniLM-L6-v2)

    Thread-safe. Lazy: the model is only loaded on first call.
    If a previous model exists but on the wrong device, it is unloaded and recreated
    (with a warning — this scenario should not occur in normal operation).
    """
    global _embedding_model_instance, _embedding_model_device
    target_device = _resolve_embedding_device(requested_device)

    with _embedding_model_lock:
        if (
            _embedding_model_instance is not None
            and _embedding_model_device == target_device
        ):
            return _embedding_model_instance

        # If we need a different device, unload the previous instance first
        if _embedding_model_instance is not None:
            try:
                import torch as _torch

                _embedding_model_instance.to("cpu")
            except Exception:
                pass
            del _embedding_model_instance
            _embedding_model_instance = None
            _embedding_model_device = None
            gc.collect()
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:
                pass

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=target_device)
        _embedding_model_instance = model
        _embedding_model_device = target_device
        try:
            from logging import getLogger

            getLogger("AgroVision.Embedding").info(
                "Shared embedding model loaded on device=%s (shared singleton)",
                target_device,
            )
        except Exception:
            pass
        return _embedding_model_instance


def get_embedding_device() -> str | None:
    """Return the device of the currently-loaded singleton, or None if not loaded."""
    return _embedding_model_device


def encode_texts(
    texts: list[str],
    *,
    requested_device: str | None = None,
    batch_size: int = 100,
    show_progress_bar: bool = False,
    normalize_embeddings: bool = False,
    **kwargs,
):
    """
    Encode a list of texts using the shared singleton embedding model.

    Convenience wrapper that ensures the correct device is used both for the
    model itself and for the encode() call, and safely handles CUDA OOM by
    retrying with a smaller batch size once.
    """
    model = get_embedding_model(requested_device=requested_device)
    device = _embedding_model_device or _resolve_embedding_device(requested_device)
    # ChromaDB expects float32 numpy arrays — match previous behavior exactly.
    kwargs.pop("convert_to_numpy", None)
    kwargs.pop("device", None)

    try:
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            device=device,
            **kwargs,
        )
    except RuntimeError as exc:
        # Retry once with halved batch size on CUDA OOM
        msg = str(exc).lower()
        if device.startswith("cuda") and ("out of memory" in msg or "oom" in msg):
            try:
                import torch as _torch
                _torch.cuda.empty_cache()
            except Exception:
                pass
            smaller_bs = max(8, batch_size // 2)
            try:
                from logging import getLogger

                getLogger("AgroVision.Embedding").warning(
                    "Embedding CUDA OOM at bs=%d; retrying at bs=%d", batch_size, smaller_bs
                )
            except Exception:
                pass
            return model.encode(
                texts,
                batch_size=smaller_bs,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True,
                device=device,
                **kwargs,
            )
        raise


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