"""
BM25 Index construction from ChromaDB document chunks.

Extracts canonical chunks, IDs, and metadata from ChromaDB, tokenizes the corpus,
and constructs the BM25Okapi index.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from retrieval.bm25.storage import BM25Storage, DEFAULT_BM25_DIR
from retrieval.bm25.tokenizer import tokenize

logger = logging.getLogger("AgroVision.BM25.Index")

DEFAULT_CHROMA_PATH = "vector_db"
DEFAULT_COLLECTION_NAME = "agricultural_knowledge"


def fetch_chromadb_corpus(
    chroma_path: str = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> tuple[list[str], list[str], list[str], list[dict[str, Any]]]:
    """
    Fetch all indexed chunks from ChromaDB.
    Returns (chunk_ids, doc_ids, texts, metadatas).
    """
    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_collection(name=collection_name)
    count = collection.count()

    if count == 0:
        raise ValueError(
            f"ChromaDB collection '{collection_name}' is empty. Ingest PDFs first."
        )

    records = collection.get(include=["documents", "metadatas"])
    chunk_ids = records.get("ids", [])
    texts = records.get("documents", [])
    metadatas = records.get("metadatas", [])

    if len(chunk_ids) != len(texts) or len(chunk_ids) != len(metadatas):
        raise ValueError(
            f"Corpus dimension mismatch in ChromaDB: {len(chunk_ids)} IDs, "
            f"{len(texts)} texts, {len(metadatas)} metadatas."
        )

    doc_ids = [m.get("document_id", "unknown") for m in metadatas]

    logger.info("Fetched %d records from ChromaDB '%s'", len(chunk_ids), collection_name)
    return chunk_ids, doc_ids, texts, metadatas


def build_bm25_index(
    storage: BM25Storage | None = None,
    chroma_path: str = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    force: bool = False,
) -> dict[str, Any]:
    """
    Build or update BM25 index from ChromaDB corpus.
    
    If index exists on disk and is not stale, loading is performed unless force=True.
    Returns summary statistics of the build operation.
    """
    start_time = time.perf_counter()
    storage = storage or BM25Storage(DEFAULT_BM25_DIR)

    # 1. Fetch ChromaDB records
    chunk_ids, doc_ids, texts, metadatas = fetch_chromadb_corpus(
        chroma_path=chroma_path,
        collection_name=collection_name,
    )

    # 2. Check if existing index is fresh
    if not force and not storage.is_stale(chunk_ids, doc_ids):
        logger.info("BM25 index is up-to-date. Skipping rebuild.")
        manifest = storage.load_manifest() or {}
        return {
            "status": "up_to_date",
            "total_chunks": len(chunk_ids),
            "rebuilt": False,
            "manifest": manifest,
        }

    # 3. Tokenize corpus
    logger.info("Tokenizing %d chunks for BM25...", len(texts))
    tokenized_corpus = [tokenize(text) for text in texts]

    # 4. Construct BM25Okapi model
    logger.info("Fitting BM25Okapi model...")
    bm25_model = BM25Okapi(tokenized_corpus)

    # 5. Persist to storage
    storage.save(
        bm25_model=bm25_model,
        chunk_ids=chunk_ids,
        doc_ids=doc_ids,
        texts=texts,
        metadatas=metadatas,
    )

    elapsed = time.perf_counter() - start_time
    logger.info("BM25 index built and persisted in %.2f seconds.", elapsed)

    return {
        "status": "built",
        "total_chunks": len(chunk_ids),
        "rebuilt": True,
        "elapsed_seconds": round(elapsed, 4),
        "storage_dir": str(storage.storage_dir),
    }
