"""
Score Normalization and Weighted Fusion Calculations.

Normalizes raw scores per retrieval source independently to [0.0, 1.0],
validates and standardizes fusion weights, and computes fused relevance scores.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("AgroVision.Retrieval.Scorer")


def normalize_weights(
    vector_weight: float | int | None,
    bm25_weight: float | int | None,
    graph_weight: float | int | None,
    default_vector: float = 0.45,
    default_bm25: float = 0.30,
    default_graph: float = 0.25,
) -> dict[str, float]:
    """
    Validate and automatically normalize fusion weights to sum to 1.0.

    Raises:
        ValueError: If weights are negative, non-numeric, or all sum to zero.
    """
    v_w = float(vector_weight if vector_weight is not None else default_vector)
    b_w = float(bm25_weight if bm25_weight is not None else default_bm25)
    g_w = float(graph_weight if graph_weight is not None else default_graph)

    if v_w < 0.0 or b_w < 0.0 or g_w < 0.0:
        raise ValueError(
            f"Fusion weights must be non-negative. Received: vector={v_w}, bm25={b_w}, graph={g_w}"
        )

    total = v_w + b_w + g_w
    if total <= 0.0:
        raise ValueError(
            f"Total fusion weight must be greater than zero. Received sum: {total}"
        )

    return {
        "vector": round(v_w / total, 4),
        "bm25": round(b_w / total, 4),
        "graph": round(g_w / total, 4),
    }


def normalize_min_max(raw_scores: list[float]) -> list[float]:
    """
    Min-max normalize a list of raw scores into [0.0, 1.0].

    Edge Cases:
    - Empty list: returns empty list.
    - max_score == min_score: returns 1.0 for each positive candidate (0.0 if non-positive).
    """
    if not raw_scores:
        return []

    min_s = min(raw_scores)
    max_s = max(raw_scores)

    if abs(max_s - min_s) < 1e-9:
        fallback = 1.0 if max_s > 0.0 else 0.0
        return [fallback] * len(raw_scores)

    return [round((s - min_s) / (max_s - min_s), 4) for s in raw_scores]


def compute_graph_rank_scores(count: int) -> list[float]:
    """
    Derive deterministic monotonic relevance scores from Graph RAG rank order.

    Graph RAG outputs facts sorted by domain priority (Crop-Disease -> Management -> Pathogens -> Conditions).
    Rank 0 -> 1.0, Rank 1 -> 0.9, Rank 2 -> 0.8, etc., with a minimum floor of 0.1.
    """
    scores: list[float] = []
    for i in range(count):
        score = max(0.1, 1.0 - (0.1 * i))
        scores.append(round(score, 4))
    return scores


def calculate_fused_score(
    normalized_scores: dict[str, float],
    weights: dict[str, float],
) -> float:
    """
    Compute final fused score as a weighted sum of normalized source scores.

    Missing source scores contribute 0.0.
    """
    final = 0.0
    for source, weight in weights.items():
        score = normalized_scores.get(source, 0.0)
        final += weight * score
    return round(final, 4)
