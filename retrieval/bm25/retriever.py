"""
BM25 Retriever for executing keyword-based agricultural search.

Loads persisted BM25 artifacts from disk, tokenizes queries, enforces canonical
crop filtering, and returns structured result dictionaries.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from retrieval.bm25.storage import BM25Storage, DEFAULT_BM25_DIR
from retrieval.bm25.tokenizer import tokenize

logger = logging.getLogger("AgroVision.BM25.Retriever")

# Canonical crop aliases matching llm/rag_service.py
CROP_ALIASES: dict[str, str] = {
    "maize": "corn",
    "tapioca": "cassava",
    "chilli": "chili",
    "capsicum": "chili",
    "bellpepper": "chili",
    "pepper bell": "chili",
}


def normalize_crop_name(crop: str | None) -> str | None:
    """Normalize crop name to canonical lowercase representation."""
    if not crop:
        return None
    cleaned = crop.strip().lower()
    return CROP_ALIASES.get(cleaned, cleaned)


class BM25Retriever:
    """Loads persisted BM25 index and executes fast keyword retrieval."""

    def __init__(self, storage_dir: Path | str = DEFAULT_BM25_DIR) -> None:
        self.storage = BM25Storage(storage_dir)
        self.model: BM25Okapi | None = None
        self.corpus_data: dict[str, Any] | None = None
        self.manifest: dict[str, Any] | None = None
        self._loaded: bool = False

    @property
    def is_available(self) -> bool:
        """Return True if index exists on disk or is loaded in memory."""
        return self._loaded or self.storage.exists()

    def load_index(self) -> None:
        """Load persisted BM25 model and corpus mappings into memory."""
        if self._loaded:
            return

        bm25_model, corpus_data, manifest = self.storage.load()
        self.model = bm25_model
        self.corpus_data = corpus_data
        self.manifest = manifest
        self._loaded = True
        logger.info(
            "BM25 index successfully loaded from %s (%d chunks)",
            self.storage.storage_dir,
            manifest.get("total_chunks", 0),
        )

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load_index()

    def search(
        self,
        query: str,
        top_k: int = 4,
        crop: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute BM25 keyword search for a query string.
        
        Args:
            query: Agricultural query text.
            top_k: Maximum number of results to return.
            crop: Optional crop name filter (supports aliases like 'maize' -> 'corn').
            
        Returns:
            List of structured chunk dictionaries sorted by BM25 score descending.
        """
        self._ensure_loaded()
        assert self.model is not None and self.corpus_data is not None

        query_tokens = tokenize(query)
        if not query_tokens:
            logger.warning("Query '%s' yielded zero searchable tokens.", query)
            return []

        # 1. Compute BM25 scores for all chunks in the corpus
        scores = self.model.get_scores(query_tokens)

        chunk_ids = self.corpus_data["chunk_ids"]
        doc_ids = self.corpus_data["doc_ids"]
        texts = self.corpus_data["texts"]
        metadatas = self.corpus_data["metadatas"]
        crops = self.corpus_data["crops"]

        # 2. Determine candidate indices based on optional crop filter
        canonical_crop = normalize_crop_name(crop)
        if canonical_crop:
            candidate_indices = [
                i for i, c in enumerate(crops) if c == canonical_crop
            ]
            # Fallback to general/all chunks if crop has no specific chunks in index
            if not candidate_indices:
                logger.info(
                    "No chunks found matching crop='%s'. Falling back to full corpus.",
                    canonical_crop,
                )
                candidate_indices = list(range(len(chunk_ids)))
        else:
            candidate_indices = list(range(len(chunk_ids)))

        # 3. Filter and sort candidate scores
        scored_candidates: list[tuple[int, float]] = []
        for idx in candidate_indices:
            score = float(scores[idx])
            # Only include non-zero scoring candidates
            if score > 0.0:
                scored_candidates.append((idx, score))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)
        top_candidates = scored_candidates[:top_k]

        # 4. Format structured output
        results: list[dict[str, Any]] = []
        for idx, score in top_candidates:
            results.append(
                {
                    "chunk_id": chunk_ids[idx],
                    "document_id": doc_ids[idx],
                    "text": texts[idx],
                    "metadata": metadatas[idx],
                    "bm25_score": round(score, 4),
                }
            )

        logger.info(
            "BM25 search: query='%s', crop='%s', candidates=%d, returned=%d",
            query,
            canonical_crop,
            len(scored_candidates),
            len(results),
        )
        return results
