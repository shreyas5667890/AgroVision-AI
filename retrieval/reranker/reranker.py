"""
Cross-Encoder Reranker Engine for AgroVision AI.

Implements deep neural cross-attention scoring over candidate pairs (query, candidate_text)
using sentence-transformers CrossEncoder.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from config import (
    RERANKER_BATCH_SIZE,
    RERANKER_CANDIDATE_K,
    RERANKER_DEVICE,
    RERANKER_FINAL_K,
    RERANKER_MODEL,
)
from retrieval.reranker.formatter import format_candidate_text, validate_candidate
from retrieval.reranker.models import RerankedCandidate, RerankedRetrievalResponse

logger = logging.getLogger("AgroVision.Retrieval.Reranker")


class CrossEncoderReranker:
    """
    Cross-Encoder Reranker with lazy loading, batching, and metadata preservation.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or RERANKER_MODEL
        self.device = device or RERANKER_DEVICE
        self._model = None
        self._model_load_error: str | None = None

    @property
    def model(self) -> Any:
        """Lazy-loaded CrossEncoder instance."""
        if self._model is None and self._model_load_error is None:
            try:
                from sentence_transformers import CrossEncoder

                kwargs: dict[str, Any] = {}
                if self.device:
                    kwargs["device"] = self.device

                logger.info(
                    f"Loading CrossEncoder model '{self.model_name}' (device: {self.device or 'auto'})..."
                )
                self._model = CrossEncoder(self.model_name, **kwargs)
                logger.info(f"CrossEncoder model '{self.model_name}' loaded successfully.")
            except Exception as exc:
                self._model_load_error = str(exc)
                logger.error(
                    f"Failed to initialize CrossEncoder '{self.model_name}': {exc}",
                    exc_info=True,
                )
        return self._model

    @property
    def is_available(self) -> bool:
        """Check if the CrossEncoder model is loaded or loadable without error."""
        return self.model is not None and self._model_load_error is None

    def rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        final_k: int = RERANKER_FINAL_K,
        batch_size: int = RERANKER_BATCH_SIZE,
    ) -> RerankedRetrievalResponse:
        """
        Rerank candidate pool using joint Cross-Encoder scoring.

        Args:
            query: Natural language query string.
            candidates: List of fused candidate dictionaries from Retrieval Fusion.
            final_k: Number of top reranked candidates to return.
            batch_size: Inference batch size.

        Returns:
            RerankedRetrievalResponse: Normalized, sorted top-K reranked evidence.
        """
        start_time = time.time()
        received_count = len(candidates)

        # 1. Handle empty candidate pool cleanly
        if not candidates:
            return RerankedRetrievalResponse(
                available=True,
                results=[],
                candidate_k=received_count,
                final_k=final_k,
                candidates_received=0,
                candidates_scored=0,
                candidates_skipped=0,
                latency_ms=0.0,
                model=self.model_name,
                device=str(self.device or "auto"),
            )

        # 2. Check model availability
        if not self.is_available:
            logger.error("CrossEncoder reranker model is unavailable.")
            return RerankedRetrievalResponse(
                available=False,
                results=[],
                candidate_k=received_count,
                final_k=final_k,
                candidates_received=received_count,
                candidates_scored=0,
                candidates_skipped=0,
                latency_ms=0.0,
                model=self.model_name,
                device=str(self.device or "auto"),
                errors={"model": self._model_load_error or "CrossEncoder model unavailable"},
            )

        # 3. Validate and format candidates
        valid_items: list[tuple[dict[str, Any], str]] = []
        skipped_count = 0

        for cand in candidates:
            is_valid, reason = validate_candidate(cand)
            if is_valid:
                formatted_text = format_candidate_text(cand)
                if formatted_text:
                    valid_items.append((cand, formatted_text))
                else:
                    skipped_count += 1
                    logger.debug(f"Candidate {cand.get('candidate_id')} produced empty formatted text.")
            else:
                skipped_count += 1
                logger.debug(f"Candidate skipped: {reason}")

        if not valid_items:
            latency = round((time.time() - start_time) * 1000, 2)
            return RerankedRetrievalResponse(
                available=True,
                results=[],
                candidate_k=received_count,
                final_k=final_k,
                candidates_received=received_count,
                candidates_scored=0,
                candidates_skipped=skipped_count,
                latency_ms=latency,
                model=self.model_name,
                device=str(self.device or "auto"),
            )

        # 4. Construct pairs and execute batch prediction
        pairs = [(query, text) for _, text in valid_items]
        inference_start = time.time()
        try:
            scores = self.model.predict(pairs, batch_size=batch_size)
        except Exception as exc:
            logger.error(f"CrossEncoder inference failed: {exc}", exc_info=True)
            return RerankedRetrievalResponse(
                available=False,
                results=[],
                candidate_k=received_count,
                final_k=final_k,
                candidates_received=received_count,
                candidates_scored=0,
                candidates_skipped=skipped_count,
                latency_ms=round((time.time() - start_time) * 1000, 2),
                model=self.model_name,
                device=str(self.device or "auto"),
                errors={"inference": str(exc)},
            )

        inference_ms = round((time.time() - inference_start) * 1000, 2)

        # 5. Build RerankedCandidate list preserving all evidence metadata
        scored_candidates: list[RerankedCandidate] = []
        for (cand, text), score in zip(valid_items, scores):
            source_type = cand.get("source_type", [])
            if isinstance(source_type, str):
                source_type = [source_type]

            # Deep preservation of metadata
            meta: dict[str, Any] = dict(cand.get("metadata") or {})
            if "document_metadata" in cand:
                meta["document_metadata"] = cand["document_metadata"]
            if "provenance" in cand:
                meta["provenance"] = cand["provenance"]
            if "source_scores" in cand:
                meta["source_scores"] = cand["source_scores"]
            if "normalized_scores" in cand:
                meta["normalized_scores"] = cand["normalized_scores"]

            # Preserve graph entity fields in metadata
            for key in ("subject", "relationship", "object", "fact", "raw_evidence"):
                if key in cand and cand[key] is not None:
                    meta[key] = cand[key]

            reranked_obj = RerankedCandidate(
                rank=0,  # Assigned after sorting
                candidate_id=cand["candidate_id"],
                chunk_id=cand.get("chunk_id"),
                text=text,
                source_type=source_type,
                source_count=cand.get("source_count", len(source_type)),
                retrieval_score=float(cand.get("score", 0.0)),
                reranker_score=float(score),
                metadata=meta,
            )
            scored_candidates.append(reranked_obj)

        # 6. Sort descending by reranker_score with deterministic tie-breakers
        scored_candidates.sort(
            key=lambda c: (-c.reranker_score, -c.retrieval_score, c.candidate_id)
        )

        # 7. Slice top final_k and assign 1-indexed rank
        top_candidates = scored_candidates[:final_k]
        for idx, item in enumerate(top_candidates, 1):
            item.rank = idx

        total_latency = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"Reranker: candidate_k={received_count}, scored={len(valid_items)}, "
            f"skipped={skipped_count}, final_k={len(top_candidates)}, "
            f"inference={inference_ms}ms, total={total_latency}ms"
        )

        active_device = str(self.device or getattr(self.model, "device", "auto"))

        return RerankedRetrievalResponse(
            available=True,
            results=[c.to_dict() for c in top_candidates],
            candidate_k=received_count,
            final_k=final_k,
            candidates_received=received_count,
            candidates_scored=len(valid_items),
            candidates_skipped=skipped_count,
            latency_ms=total_latency,
            model=self.model_name,
            device=active_device,
        )
