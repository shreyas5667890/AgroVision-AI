"""RAG service using the existing ChromaDB vector store."""

from __future__ import annotations

import os
from typing import Any

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional at runtime
    chromadb = None
    SentenceTransformer = None


VECTOR_DB = "vector_db"
COLLECTION_NAME = "agricultural_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class RAGService:
    """Retrieve agricultural knowledge chunks for a generated query."""

    def __init__(self) -> None:
        self.client = None
        self.collection = None
        self.embedding_model = None
        self.available = False
        self._initialize()

    def _initialize(self) -> None:
        if chromadb is None or SentenceTransformer is None:
            return
        if not os.path.isdir(VECTOR_DB):
            return
        try:
            self.client = chromadb.PersistentClient(path=VECTOR_DB)
            self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)
            if self.collection.count() == 0:
                return
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            self.available = True
        except Exception:
            self.available = False

    def retrieve(self, query: str, crop: str | None = None, n_results: int = 4) -> dict[str, Any]:
        if not self.available or self.collection is None or self.embedding_model is None:
            return {
                "success": False,
                "message": (
                    "Vector database is empty or unavailable. "
                    "Run embeddings/create_embedding.py to index knowledge base PDFs."
                ),
                "chunks": [],
            }

        embedding = self.embedding_model.encode([query])[0].tolist()
        where_filter = {"source": crop} if crop else None

        try:
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results,
                where=where_filter,
            )
        except Exception:
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results,
            )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        chunks = []
        for doc, meta, distance in zip(documents, metadatas, distances):
            chunks.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "distance": distance,
                }
            )

        return {
            "success": True,
            "query": query,
            "chunks": chunks,
            "chunk_count": len(chunks),
        }


_rag_service: RAGService | None = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service
