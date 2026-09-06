"""
Storage and persistence manager for BM25 lexical index.

Handles serialization to vector_db/bm25/, index loading, metadata mappings,
and stale-index detection against the ChromaDB corpus.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger("AgroVision.BM25.Storage")

DEFAULT_BM25_DIR = Path("vector_db/bm25")
MANIFEST_FILENAME = "manifest.json"
MODEL_FILENAME = "bm25_model.pkl"
DATA_FILENAME = "corpus_data.pkl"
SCHEMA_VERSION = "1.0"


def compute_corpus_fingerprint(chunk_ids: list[str], doc_ids: list[str]) -> str:
    """Compute deterministic SHA-256 fingerprint from ordered (chunk_id, doc_id) pairs."""
    hasher = hashlib.sha256()
    for cid, did in sorted(zip(chunk_ids, doc_ids)):
        hasher.update(f"{cid}:{did}\n".encode())
    return hasher.hexdigest()


class BM25Storage:
    """Manages disk persistence and stale detection for BM25 index artifacts."""

    def __init__(self, storage_dir: Path | str = DEFAULT_BM25_DIR) -> None:
        self.storage_dir = Path(storage_dir)
        self.manifest_path = self.storage_dir / MANIFEST_FILENAME
        self.model_path = self.storage_dir / MODEL_FILENAME
        self.data_path = self.storage_dir / DATA_FILENAME

    def exists(self) -> bool:
        """Check if all required BM25 index artifacts exist on disk."""
        return (
            self.manifest_path.exists()
            and self.model_path.exists()
            and self.data_path.exists()
        )

    def load_manifest(self) -> dict[str, Any] | None:
        """Load manifest JSON file if it exists."""
        if not self.manifest_path.exists():
            return None
        try:
            with self.manifest_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to load BM25 manifest: %s", exc)
            return None

    def is_stale(self, current_chunk_ids: list[str], current_doc_ids: list[str]) -> bool:
        """
        Determine whether the persisted BM25 index is out of sync with ChromaDB.
        Checks artifact existence, chunk counts, and SHA-256 corpus fingerprint.
        """
        if not self.exists():
            return True

        manifest = self.load_manifest()
        if not manifest:
            return True

        if manifest.get("schema_version") != SCHEMA_VERSION:
            logger.info("BM25 schema version mismatch. Index is stale.")
            return True

        if manifest.get("total_chunks") != len(current_chunk_ids):
            logger.info(
                "BM25 chunk count mismatch (manifest: %d, current: %d). Index is stale.",
                manifest.get("total_chunks", 0),
                len(current_chunk_ids),
            )
            return True

        current_fingerprint = compute_corpus_fingerprint(current_chunk_ids, current_doc_ids)
        if manifest.get("corpus_fingerprint") != current_fingerprint:
            logger.info("BM25 corpus fingerprint mismatch. Index is stale.")
            return True

        return False

    def save(
        self,
        bm25_model: BM25Okapi,
        chunk_ids: list[str],
        doc_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Persist BM25Okapi model, corpus records, and manifest to disk."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        fingerprint = compute_corpus_fingerprint(chunk_ids, doc_ids)

        # 1. Save BM25Okapi model
        with self.model_path.open("wb") as f:
            pickle.dump(bm25_model, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 2. Save corpus records
        corpus_data = {
            "chunk_ids": chunk_ids,
            "doc_ids": doc_ids,
            "texts": texts,
            "metadatas": metadatas,
            "crops": [m.get("crop", "unknown") for m in metadatas],
        }
        with self.data_path.open("wb") as f:
            pickle.dump(corpus_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 3. Save manifest
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_chunks": len(chunk_ids),
            "corpus_fingerprint": fingerprint,
            "storage_dir": str(self.storage_dir),
            "model_file": MODEL_FILENAME,
            "data_file": DATA_FILENAME,
        }
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(
            "Saved BM25 index to %s (%d chunks, fingerprint=%s)",
            self.storage_dir,
            len(chunk_ids),
            fingerprint[:8],
        )

    def load(self) -> tuple[BM25Okapi, dict[str, Any], dict[str, Any]]:
        """
        Load the persisted BM25Okapi model, corpus data, and manifest from disk.
        Raises FileNotFoundError if artifacts are missing.
        """
        if not self.exists():
            raise FileNotFoundError(
                f"BM25 index artifacts not found at {self.storage_dir}. Build index first."
            )

        manifest = self.load_manifest()
        if not manifest:
            raise ValueError(f"Corrupted or missing manifest at {self.manifest_path}")

        with self.model_path.open("rb") as f:
            bm25_model = pickle.load(f)

        with self.data_path.open("rb") as f:
            corpus_data = pickle.load(f)

        return bm25_model, corpus_data, manifest
