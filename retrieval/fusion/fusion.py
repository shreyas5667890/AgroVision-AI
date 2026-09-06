"""
Retrieval Fusion Orchestration Engine.

Merges multi-source retrieval candidates (ChromaDB, BM25, Neo4j Graph RAG),
deduplicates document chunks, merges multi-source consensus, normalizes scores,
and computes weighted fusion ranking.
"""

from __future__ import annotations

import logging
from typing import Any

from retrieval.fusion.models import FusedCandidate
from retrieval.fusion.normalizer import (
    normalize_bm25_candidate,
    normalize_graph_candidate,
    normalize_vector_candidate,
)
from retrieval.fusion.scorer import (
    calculate_fused_score,
    compute_graph_rank_scores,
    normalize_min_max,
    normalize_weights,
)

logger = logging.getLogger("AgroVision.Retrieval.Fusion")


class RetrievalFusion:
    """Combines vector, lexical, and graph candidates into a single ranked pool."""

    def __init__(
        self,
        default_weights: dict[str, float] | None = None,
    ) -> None:
        self.default_weights = default_weights or {
            "vector": 0.45,
            "bm25": 0.30,
            "graph": 0.25,
        }

    def fuse(
        self,
        vector_results: list[dict[str, Any]] | None = None,
        bm25_results: list[dict[str, Any]] | None = None,
        graph_results: list[dict[str, Any]] | None = None,
        weights: dict[str, float] | None = None,
        top_k: int = 10,
    ) -> tuple[list[FusedCandidate], dict[str, float], dict[str, Any]]:
        """
        Execute candidate normalization, deduplication, score normalization,
        and weighted ranking.

        Args:
            vector_results: Raw chunk dictionaries from ChromaDB.
            bm25_results: Raw chunk dictionaries from BM25.
            graph_results: Raw fact dictionaries from Graph RAG.
            weights: Optional custom weights dictionary.
            top_k: Maximum number of fused candidates to return.

        Returns:
            tuple of (fused_candidates, effective_weights, metrics_dict)
        """
        v_list = vector_results or []
        b_list = bm25_results or []
        g_list = graph_results or []

        # 1. Resolve and validate weights
        w_input = weights or self.default_weights
        effective_weights = normalize_weights(
            vector_weight=w_input.get("vector"),
            bm25_weight=w_input.get("bm25"),
            graph_weight=w_input.get("graph"),
            default_vector=self.default_weights.get("vector", 0.45),
            default_bm25=self.default_weights.get("bm25", 0.30),
            default_graph=self.default_weights.get("graph", 0.25),
        )

        total_before_dedup = len(v_list) + len(b_list) + len(g_list)

        # 2. Normalize and group document candidates (ChromaDB + BM25)
        # Key by chunk_id to detect cross-source duplicates
        doc_candidates: dict[str, dict[str, Any]] = {}

        for raw_v in v_list:
            norm_v = normalize_vector_candidate(raw_v)
            cid = norm_v["chunk_id"]
            if not cid:
                continue
            doc_candidates[cid] = {
                "candidate_id": cid,
                "chunk_id": cid,
                "text": norm_v["text"],
                "source_types": ["vector"],
                "source_count": 1,
                "raw_scores": {"vector": norm_v["raw_score"]},
                "document_metadata": norm_v["document_metadata"],
                "provenance": norm_v["provenance"],
                "metadata": norm_v["metadata"],
            }

        for raw_b in b_list:
            norm_b = normalize_bm25_candidate(raw_b)
            cid = norm_b["chunk_id"]
            if not cid:
                continue
            if cid in doc_candidates:
                # Merge cross-source duplicate: ChromaDB + BM25 agreement!
                existing = doc_candidates[cid]
                if "bm25" not in existing["source_types"]:
                    existing["source_types"].append("bm25")
                    existing["source_count"] += 1
                existing["raw_scores"]["bm25"] = norm_b["raw_score"]
                # Update text or metadata if missing
                if not existing["text"] and norm_b["text"]:
                    existing["text"] = norm_b["text"]
                existing["metadata"].update(norm_b["metadata"])
            else:
                doc_candidates[cid] = {
                    "candidate_id": cid,
                    "chunk_id": cid,
                    "text": norm_b["text"],
                    "source_types": ["bm25"],
                    "source_count": 1,
                    "raw_scores": {"bm25": norm_b["raw_score"]},
                    "document_metadata": norm_b["document_metadata"],
                    "provenance": norm_b["provenance"],
                    "metadata": norm_b["metadata"],
                }

        # 3. Normalize graph candidates
        graph_candidates: list[dict[str, Any]] = []
        seen_graph_keys: set[tuple[str, str, str, str, str]] = set()

        for idx, raw_g in enumerate(g_list):
            norm_g = normalize_graph_candidate(raw_g, rank_idx=idx)
            g_key = (
                norm_g["subject"].lower(),
                norm_g["relationship"],
                norm_g["object"].lower(),
                norm_g["document_metadata"].get("document_id") or "",
                str(norm_g["document_metadata"].get("page") or ""),
            )
            if g_key not in seen_graph_keys:
                seen_graph_keys.add(g_key)
                graph_candidates.append({
                    "candidate_id": norm_g["candidate_id"],
                    "chunk_id": None,
                    "text": None,
                    "fact": norm_g["fact"],
                    "subject": norm_g["subject"],
                    "relationship": norm_g["relationship"],
                    "object": norm_g["object"],
                    "source_types": ["graph"],
                    "source_count": 1,
                    "raw_scores": {"graph": 1.0},  # Will be assigned rank score below
                    "document_metadata": norm_g["document_metadata"],
                    "provenance": norm_g["provenance"],
                    "metadata": norm_g["metadata"],
                })

        total_after_dedup = len(doc_candidates) + len(graph_candidates)

        # 4. Score Normalization per Source
        # A. Vector score normalization
        vector_cands = [c for c in doc_candidates.values() if "vector" in c["raw_scores"]]
        if vector_cands:
            v_raws = [c["raw_scores"]["vector"] for c in vector_cands]
            v_normed = normalize_min_max(v_raws)
            for c, norm_val in zip(vector_cands, v_normed):
                if "normalized_scores" not in c:
                    c["normalized_scores"] = {}
                c["normalized_scores"]["vector"] = norm_val

        # B. BM25 score normalization
        bm25_cands = [c for c in doc_candidates.values() if "bm25" in c["raw_scores"]]
        if bm25_cands:
            b_raws = [c["raw_scores"]["bm25"] for c in bm25_cands]
            b_normed = normalize_min_max(b_raws)
            for c, norm_val in zip(bm25_cands, b_normed):
                if "normalized_scores" not in c:
                    c["normalized_scores"] = {}
                c["normalized_scores"]["bm25"] = norm_val

        # C. Graph score assignment (monotonic rank scores)
        if graph_candidates:
            g_normed = compute_graph_rank_scores(len(graph_candidates))
            for c, norm_val in zip(graph_candidates, g_normed):
                c["raw_scores"]["graph"] = norm_val
                c["normalized_scores"] = {"graph": norm_val}

        # 5. Build Unified FusedCandidate objects & compute final weighted scores
        all_candidates: list[FusedCandidate] = []

        # Add document candidates
        for c in doc_candidates.values():
            norm_scores = c.get("normalized_scores", {})
            final_score = calculate_fused_score(norm_scores, effective_weights)
            all_candidates.append(
                FusedCandidate(
                    candidate_id=c["candidate_id"],
                    source_types=sorted(c["source_types"]),
                    source_count=c["source_count"],
                    chunk_id=c["chunk_id"],
                    text=c["text"],
                    fact=None,
                    subject=None,
                    relationship=None,
                    object=None,
                    score=final_score,
                    source_scores=c["raw_scores"],
                    normalized_scores=norm_scores,
                    document_metadata=c["document_metadata"],
                    provenance=c["provenance"],
                    metadata=c.get("metadata", {}),
                )
            )

        # Add graph candidates
        for c in graph_candidates:
            norm_scores = c.get("normalized_scores", {})
            final_score = calculate_fused_score(norm_scores, effective_weights)
            all_candidates.append(
                FusedCandidate(
                    candidate_id=c["candidate_id"],
                    source_types=["graph"],
                    source_count=1,
                    chunk_id=None,
                    text=None,
                    fact=c["fact"],
                    subject=c["subject"],
                    relationship=c["relationship"],
                    object=c["object"],
                    score=final_score,
                    source_scores=c["raw_scores"],
                    normalized_scores=norm_scores,
                    document_metadata=c["document_metadata"],
                    provenance=c["provenance"],
                    metadata=c.get("metadata", {}),
                )
            )

        # 6. Candidate Ranking with deterministic tie-breaking:
        # 1. final_score descending
        # 2. source_count descending (multi-source agreement bonus)
        # 3. candidate_id ascending (deterministic tie-breaker)
        all_candidates.sort(
            key=lambda item: (-item.score, -item.source_count, item.candidate_id)
        )

        # 7. Apply top_k truncation
        fused_pool = all_candidates[:top_k]

        metrics = {
            "vector_candidates": len(v_list),
            "bm25_candidates": len(b_list),
            "graph_candidates": len(g_list),
            "total_before_dedup": total_before_dedup,
            "total_after_dedup": total_after_dedup,
            "fused_returned": len(fused_pool),
        }

        logger.info(
            f"Retrieval Fusion complete: {metrics['total_before_dedup']} raw candidates -> "
            f"{metrics['total_after_dedup']} deduped -> top_{top_k} returned."
        )

        return fused_pool, effective_weights, metrics
