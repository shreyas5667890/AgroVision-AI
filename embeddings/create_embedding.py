"""
Knowledge Base PDF Ingestion Pipeline for AgroVision AI.

Extracts text from agricultural PDF documents, produces deterministic document
and chunk identifiers, attaches verified metadata, avoids duplicate ingestion,
and stores embeddings in persistent ChromaDB.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ==========================================
# Configuration
# ==========================================

KNOWLEDGE_BASE = "data/knowledge_base"
VECTOR_DB = "vector_db"
COLLECTION_NAME = "agricultural_knowledge"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 100

# Verified metadata registry for canonical documents (keyed by MD5 hash)
# Any unlisted/new document uses dynamic metadata inference without fabrication.
VERIFIED_DOCUMENT_REGISTRY: dict[str, dict[str, str]] = {
    "1da42edd2bb66104d44301836e605ea6": {
        "document_title": "AESA Based IPM Package: Apple",
        "organization": "DPPQ&S / NIPHM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "apple",
        "crop_name": "Apple",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "94de38c186d606dcd608176fadf57560": {
        "document_title": "AESA Based IPM Package: Banana",
        "organization": "DPPQ&S / NIPHM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "banana",
        "crop_name": "Banana",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "83327cbc902f06bcc9bf193c70aaeb33": {
        "document_title": "AESA Based IPM Package: Cherry",
        "organization": "DPPQ&S / NIPHM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "cherry",
        "crop_name": "Cherry",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "8d3b9778fbd9ca4b4a9b234262252113": {
        "document_title": "AESA Based IPM Package No. 24: Chillies / Capsicum",
        "organization": "DPPQ&S / NIPHM / NCIPM, Ministry of Agriculture, GoI",
        "year": "unknown",
        "crop": "chili",
        "crop_name": "Chili",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "a5463c82170255201d04eef064832953": {
        "document_title": "AESA Based IPM Package: Coffee",
        "organization": "DPPQ&S / NIPHM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "coffee",
        "crop_name": "Coffee",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "05a1e676c7da9fcd2d00f3b050cbbddc": {
        "document_title": "AESA Based IPM Package: Maize",
        "organization": "DPPQ&S / NIPHM / NCIPM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "corn",
        "crop_name": "Corn",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "5f2af0892b10673429096628a87f8700": {
        "document_title": "AESA Based IPM Package: Tapioca",
        "organization": "DPPQ&S / NIPHM, Ministry of Agriculture & Farmers Welfare, GoI",
        "year": "unknown",
        "crop": "cassava",
        "crop_name": "Cassava",
        "disease": "multiple",
        "topic": "ipm_package",
    },
    "69ea93dd02916b70368b4dd6c96f939a": {
        "document_title": "Package of Practices for Vegetable Crops",
        "organization": "Directorate of Extension, SKUAST-Jammu",
        "year": "2016",
        "crop": "multicrop",
        "crop_name": "Vegetables",
        "disease": "multiple",
        "topic": "cultivation_practices",
    },
}

# ==========================================
# Deterministic Identifiers
# ==========================================

def compute_document_id(file_bytes: bytes) -> str:
    """Generate deterministic document ID from content SHA-256."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"doc_{digest}"


def compute_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate deterministic chunk ID from document ID and chunk sequence."""
    return f"chk_{document_id}_{chunk_index:04d}"


def resolve_metadata(pdf_path: Path, file_bytes: bytes) -> dict[str, str]:
    """Resolve metadata using verified registry or dynamic path inference."""
    md5_hash = hashlib.md5(file_bytes).hexdigest()
    if md5_hash in VERIFIED_DOCUMENT_REGISTRY:
        reg = VERIFIED_DOCUMENT_REGISTRY[md5_hash].copy()
        return reg

    # Dynamic fallback for new documents:
    parent = pdf_path.parent.name
    if parent.lower() == "general":
        crop = "multicrop"
        crop_name = "General"
    elif parent in {"Crops", "knowledge_base"}:
        crop = "unknown"
        crop_name = "Unknown"
    else:
        crop = parent.lower()
        crop_name = parent

    return {
        "document_title": pdf_path.stem.replace("_", " ").title(),
        "organization": "unknown",
        "year": "unknown",
        "crop": crop,
        "crop_name": crop_name,
        "disease": "unknown",
        "topic": "agricultural_guide",
    }


# ==========================================
# PDF Extraction & Chunking
# ==========================================

def extract_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], int]:
    """
    Extract text page by page with PyPDF and generate overlapping chunks.
    Preserves exact text and records 1-indexed page number for each chunk.
    """
    reader = PdfReader(str(pdf_path))
    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    pages_processed = 0

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if not page_text or not page_text.strip():
            continue
        pages_processed += 1

        start = 0
        text_len = len(page_text)
        while start < text_len:
            end = start + chunk_size
            chunk_text = page_text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page_num,
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1
            start += chunk_size - chunk_overlap

    return chunks, pages_processed


# ==========================================
# Ingestion Runner
# ==========================================

def run_ingestion(
    knowledge_base_dir: str = KNOWLEDGE_BASE,
    vector_db_path: str = VECTOR_DB,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Execute complete, idempotent PDF ingestion pipeline into ChromaDB."""
    kb_path = Path(knowledge_base_dir)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_path}")

    print("========================================")
    print("AgroVision AI - Knowledge Base Ingestion")
    print("========================================")

    # 1. Discover all PDF documents
    all_pdfs = sorted(kb_path.glob("**/*.pdf"))
    print(f"Found {len(all_pdfs)} PDF files in {kb_path}")

    # 2. Check for duplicate content among discovered PDFs
    seen_hashes: dict[str, Path] = {}
    unique_pdfs: list[Path] = []
    duplicate_pdfs: list[tuple[Path, Path]] = []

    for pdf in all_pdfs:
        content_hash = hashlib.md5(pdf.read_bytes()).hexdigest()
        if content_hash in seen_hashes:
            duplicate_pdfs.append((pdf, seen_hashes[content_hash]))
            print(f"WARNING: Duplicate PDF detected: {pdf.name} (matches {seen_hashes[content_hash].name})")
        else:
            seen_hashes[content_hash] = pdf
            unique_pdfs.append(pdf)

    # 3. Connect to ChromaDB
    print(f"\nConnecting to ChromaDB at '{vector_db_path}'...")
    client = chromadb.PersistentClient(path=vector_db_path)
    collection = client.get_or_create_collection(name=collection_name)
    initial_collection_count = collection.count()
    print(f"Collection '{collection_name}' currently holds {initial_collection_count} records.")

    # 4. Extract, chunk, and prepare metadata for all unique PDFs
    print("\nExtracting and chunking documents...")
    all_chunks: list[dict[str, Any]] = []
    docs_processed = 0
    total_pages_processed = 0

    for pdf in unique_pdfs:
        file_bytes = pdf.read_bytes()
        doc_id = compute_document_id(file_bytes)
        doc_meta = resolve_metadata(pdf, file_bytes)

        doc_chunks, pages_count = extract_and_chunk_pdf(pdf)
        total_pages_processed += pages_count
        docs_processed += 1

        rel_path = pdf.as_posix()
        for c in doc_chunks:
            chunk_id = compute_chunk_id(doc_id, c["chunk_index"])
            chunk_metadata = {
                "document_id": doc_id,
                "document_title": doc_meta["document_title"],
                "source": pdf.name,
                "path": rel_path,
                "crop": doc_meta["crop"],
                "crop_name": doc_meta["crop_name"],
                "disease": doc_meta["disease"],
                "topic": doc_meta["topic"],
                "organization": doc_meta["organization"],
                "year": str(doc_meta["year"]),
                "page": int(c["page"]),
                "chunk": int(c["chunk_index"]),
            }
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": c["text"],
                    "metadata": chunk_metadata,
                }
            )

        print(
            f" - {pdf.name}: {pages_count} pages, {len(doc_chunks)} chunks, "
            f"crop='{doc_meta['crop']}', doc_id='{doc_id}'"
        )

    print(f"\nTotal candidate chunks generated: {len(all_chunks)}")

    # 5. Check ChromaDB for existing chunk IDs to prevent duplicate ingestion
    print("Checking for existing chunks in ChromaDB...")
    candidate_ids = [c["chunk_id"] for c in all_chunks]
    existing_ids = set()

    # Query existing IDs in batches
    for i in range(0, len(candidate_ids), 200):
        batch_ids = candidate_ids[i : i + 200]
        try:
            records = collection.get(ids=batch_ids)
            if records and records.get("ids"):
                existing_ids.update(records["ids"])
        except Exception:
            pass

    new_chunks = [c for c in all_chunks if c["chunk_id"] not in existing_ids]
    skipped_chunks_count = len(all_chunks) - len(new_chunks)

    print(f"Existing chunks in ChromaDB: {len(existing_ids)}")
    print(f"Chunks already indexed (skipped): {skipped_chunks_count}")
    print(f"New chunks to index: {len(new_chunks)}")

    # 6. Embed and insert new chunks
    if not new_chunks:
        print("\nAll chunks are already up-to-date in ChromaDB. No new embeddings needed.")
    else:
        print(f"\nLoading embedding model '{EMBEDDING_MODEL_NAME}'...")
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("Embedding model loaded.")

        print(f"Embedding and inserting {len(new_chunks)} chunks in batches of {BATCH_SIZE}...")
        for i in range(0, len(new_chunks), BATCH_SIZE):
            batch = new_chunks[i : i + BATCH_SIZE]
            batch_ids = [c["chunk_id"] for c in batch]
            batch_texts = [c["text"] for c in batch]
            batch_metadatas = [c["metadata"] for c in batch]

            embeddings = embedding_model.encode(batch_texts, show_progress_bar=False).tolist()

            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_metadatas,
            )
            print(f"  Indexed chunks {i + 1} to {min(i + len(batch), len(new_chunks))}...")

    final_collection_count = collection.count()
    print("\n========================================")
    print("Ingestion Summary")
    print("========================================")
    print(f"Documents discovered:     {len(all_pdfs)}")
    print(f"Unique documents:         {len(unique_pdfs)}")
    print(f"Duplicate documents:      {len(duplicate_pdfs)}")
    print(f"Documents processed:      {docs_processed}")
    print(f"Pages processed:          {total_pages_processed}")
    print(f"Total chunks generated:   {len(all_chunks)}")
    print(f"Existing chunks skipped:  {skipped_chunks_count}")
    print(f"New chunks inserted:      {len(new_chunks)}")
    print(f"ChromaDB count before:    {initial_collection_count}")
    print(f"ChromaDB count after:     {final_collection_count}")
    print("========================================")

    return {
        "documents_discovered": len(all_pdfs),
        "unique_documents": len(unique_pdfs),
        "duplicate_documents": len(duplicate_pdfs),
        "documents_processed": docs_processed,
        "pages_processed": total_pages_processed,
        "total_chunks_generated": len(all_chunks),
        "chunks_skipped": skipped_chunks_count,
        "chunks_inserted": len(new_chunks),
        "count_before": initial_collection_count,
        "count_after": final_collection_count,
    }


if __name__ == "__main__":
    run_ingestion()