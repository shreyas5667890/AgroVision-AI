"""
Relevance Checker for Corrective RAG (CRAG).

Evaluates whether retrieved and reranked evidence is sufficiently relevant
to answer the user's agricultural query using a multi-signal scoring model:
1. Query Relevance
2. Crop Match
3. Disease Match
4. Context Match
5. Source Quality
6. Cross-Encoder Reranker Signal
"""

from __future__ import annotations

import math
import re
from typing import Any

from config import (
    CRAG_RELEVANCE_THRESHOLD,
    CRAG_WEIGHT_CONTEXT,
    CRAG_WEIGHT_CROP,
    CRAG_WEIGHT_DISEASE,
    CRAG_WEIGHT_QUERY,
    CRAG_WEIGHT_RERANKER,
    CRAG_WEIGHT_SOURCE,
)
from retrieval.crag.models import RelevanceAssessment
from retrieval.query_builder import CROP_ALIASES, normalize_crop

# Intent-specific keyword indicators
INTENT_KEYWORDS: dict[str, list[str]] = {
    "disease_treatment": ["treat", "cure", "spray", "fungicide", "pesticide", "chemical", "control", "manage", "dose", "application", "application rate", "kg/ha"],
    "disease_symptoms": ["symptom", "identify", "sign", "spot", "lesion", "blight", "wilt", "rot", "color", "appearance", "concentric", "yellow"],
    "disease_prevention": ["prevent", "avoid", "protect", "sanitation", "rotation", "resistant", "clean", "hygiene"],
    "crop_cultivation": ["cultivat", "grow", "plant", "soil", "spacing", "variety", "sowing", "seed", "irrigation", "yield", "harvest"],
    "nutrient_management": ["fertiliz", "npk", "nitrogen", "phosphorus", "potassium", "nutrient", "urea", "manure", "compost"],
}


class RelevanceChecker:
    """
    Evaluates evidence sufficiency across multi-dimensional agricultural signals.
    """

    def __init__(
        self,
        threshold: float = CRAG_RELEVANCE_THRESHOLD,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.threshold = threshold
        self.weights = weights or {
            "query": CRAG_WEIGHT_QUERY,
            "crop": CRAG_WEIGHT_CROP,
            "disease": CRAG_WEIGHT_DISEASE,
            "context": CRAG_WEIGHT_CONTEXT,
            "source": CRAG_WEIGHT_SOURCE,
            "reranker": CRAG_WEIGHT_RERANKER,
        }

    @staticmethod
    def _sigmoid(x: float) -> float:
        """Numerically stable logistic sigmoid for Cross-Encoder logit normalization."""
        if x < -50.0:
            return 0.0
        if x > 50.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def evaluate(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        threshold_override: float | None = None,
    ) -> RelevanceAssessment:
        """
        Evaluate candidate evidence relevance against query and agricultural context.

        Args:
            query: Query text used for retrieval.
            candidates: Top reranked candidates (e.g. top 5).
            context: Available structured agricultural context.
            threshold_override: Optional override for relevance threshold.

        Returns:
            RelevanceAssessment: Detailed score, boolean decision, signal breakdowns, and explanation.
        """
        threshold = threshold_override if threshold_override is not None else self.threshold
        ctx = context or {}

        # If candidate pool is empty, return immediate failure
        if not candidates:
            return RelevanceAssessment(
                score=0.0,
                threshold=threshold,
                relevant=False,
                signals={
                    "query_relevance": 0.0,
                    "crop_match": 0.0,
                    "disease_match": 0.0,
                    "context_match": 0.0,
                    "source_quality": 0.0,
                    "reranker_score": 0.0,
                },
                reason="No candidate evidence was returned by the retrieval pipeline.",
            )

        # Primary candidate for scoring (Rank 1 candidate carries primary weight)
        top_cand = candidates[0]
        all_text = " ".join(
            (c.get("text") or c.get("fact") or "") for c in candidates[:3]
        ).lower()

        # 1. Query Relevance Signal
        query_score = self._eval_query_relevance(query, top_cand, all_text, ctx)

        # 2. Crop Match Signal
        crop_score = self._eval_crop_match(top_cand, all_text, ctx)

        # 3. Disease Match Signal
        disease_score = self._eval_disease_match(top_cand, all_text, ctx)

        # 4. Context Match Signal
        context_score = self._eval_context_match(top_cand, all_text, ctx)

        # 5. Source Quality Signal
        source_score = self._eval_source_quality(candidates[:3])

        # 6. Reranker Signal (normalized via sigmoid)
        raw_rerank_score = float(top_cand.get("reranker_score", 0.0))
        reranker_signal = self._sigmoid(raw_rerank_score)

        signals = {
            "query_relevance": query_score,
            "crop_match": crop_score,
            "disease_match": disease_score,
            "context_match": context_score,
            "source_quality": source_score,
            "reranker_score": reranker_signal,
        }

        # Weighted score computation
        w_query = self.weights.get("query", 0.25)
        w_crop = self.weights.get("crop", 0.25)
        w_disease = self.weights.get("disease", 0.20)
        w_ctx = self.weights.get("context", 0.10)
        w_src = self.weights.get("source", 0.10)
        w_rerank = self.weights.get("reranker", 0.10)

        total_weight = w_query + w_crop + w_disease + w_ctx + w_src + w_rerank
        relevance_score = (
            w_query * query_score
            + w_crop * crop_score
            + w_disease * disease_score
            + w_ctx * context_score
            + w_src * source_score
            + w_rerank * reranker_signal
        ) / (total_weight if total_weight > 0 else 1.0)

        is_relevant = relevance_score >= threshold

        # Build explainable decision reason
        reasons: list[str] = []
        if is_relevant:
            reasons.append(f"Evidence relevance score ({relevance_score:.3f}) meets threshold ({threshold:.3f}).")
            if crop_score >= 0.8:
                reasons.append("Strong crop alignment verified.")
            if disease_score >= 0.8:
                reasons.append("Disease/pathology matches inquiry.")
        else:
            reasons.append(f"Evidence relevance score ({relevance_score:.3f}) is below threshold ({threshold:.3f}).")
            if crop_score < 0.5:
                reasons.append("Crop mismatch or missing crop-specific guidance.")
            if disease_score < 0.5:
                reasons.append("Target disease not adequately represented in top evidence.")
            if query_score < 0.5:
                reasons.append("Evidence does not address requested inquiry intent.")
            if reranker_signal < 0.3:
                reasons.append("Low Cross-Encoder neural relevance.")

        reason_str = " ".join(reasons)

        # Annotate candidates with relevance score and breakdown
        for rank_idx, c in enumerate(candidates, 1):
            cand_rel = round(relevance_score if rank_idx == 1 else max(0.0, relevance_score - 0.04 * (rank_idx - 1)), 4)
            c["relevance_score"] = cand_rel
            c["relevance_breakdown"] = dict(signals)

        return RelevanceAssessment(
            score=relevance_score,
            threshold=threshold,
            relevant=is_relevant,
            signals=signals,
            reason=reason_str,
        )

    def evaluate_candidate(
        self,
        query: str,
        candidate: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> RelevanceAssessment:
        """Evaluate a single candidate against query and context."""
        return self.evaluate(query, [candidate], context)

    def _eval_query_relevance(

        self, query: str, top_cand: dict[str, Any], all_text: str, ctx: dict[str, Any]
    ) -> float:
        """Evaluate whether evidence matches the requested intent and key terms."""
        q_lower = query.lower()
        cand_text = (top_cand.get("text") or top_cand.get("fact") or "").lower()

        # Identify inquiry intent
        intent = ctx.get("intent")
        if not intent:
            if any(w in q_lower for w in ["treat", "cure", "spray", "fungicide", "control"]):
                intent = "disease_treatment"
            elif any(w in q_lower for w in ["symptom", "sign", "identify", "look like"]):
                intent = "disease_symptoms"
            elif any(w in q_lower for w in ["soil", "grow", "cultivat", "plant"]):
                intent = "crop_cultivation"

        score = 0.5  # Baseline

        # Intent keyword matching
        if intent in INTENT_KEYWORDS:
            keywords = INTENT_KEYWORDS[intent]
            matched_top = any(kw in cand_text for kw in keywords)
            matched_any = any(kw in all_text for kw in keywords)
            if matched_top:
                score += 0.4
            elif matched_any:
                score += 0.2

        # Core query terms overlap
        tokens = [t for t in re.findall(r"\b\w+\b", q_lower) if len(t) > 3 and t not in {"what", "how", "with", "this", "that", "from"}]
        if tokens:
            overlap = sum(1 for t in tokens if t in cand_text) / len(tokens)
            score = min(1.0, score * 0.5 + overlap * 0.5)

        return min(1.0, max(0.0, score))

    def _eval_crop_match(
        self, top_cand: dict[str, Any], all_text: str, ctx: dict[str, Any]
    ) -> float:
        """Evaluate whether evidence matches current_crop / expected crop."""
        expected_crop = normalize_crop(
            ctx.get("current_crop") or ctx.get("crop") or ctx.get("recommended_crop")
        )
        if not expected_crop or expected_crop == "unknown":
            return 1.0  # No crop constraint to violate

        # Inspect candidate metadata
        meta = top_cand.get("metadata") or {}
        doc_meta = meta.get("document_metadata") or top_cand.get("document_metadata") or {}
        cand_crop = normalize_crop(
            meta.get("crop") or doc_meta.get("crop") or meta.get("subject") or meta.get("object")
        )

        cand_text = (top_cand.get("text") or top_cand.get("fact") or "").lower()

        # Candidate belongs to an explicitly different specific crop (e.g. Rice vs Tomato)
        if cand_crop and cand_crop not in {"multicrop", "general", expected_crop}:
            return 0.1

        # Direct exact match in candidate crop metadata
        if cand_crop == expected_crop:
            return 1.0

        # Exact crop mention in candidate text
        alias = CROP_ALIASES.get(expected_crop)
        if (expected_crop and expected_crop in cand_text) or (alias and alias in cand_text):
            return 1.0

        # General / multicrop document (e.g. pop-vegetable.pdf covers multiple crops)
        if cand_crop in {"multicrop", "general"}:
            if expected_crop in all_text:
                return 0.8
            return 0.6

        if expected_crop in all_text:
            return 0.4
        return 0.1

    def _eval_disease_match(
        self, top_cand: dict[str, Any], all_text: str, ctx: dict[str, Any]
    ) -> float:
        """Evaluate whether evidence addresses expected disease (if disease query)."""
        expected_disease = ctx.get("primary_disease") or ctx.get("disease")
        if not expected_disease:
            # Check normalized disease predictions
            preds = ctx.get("normalized_disease_predictions") or ctx.get("disease_predictions") or []
            if preds and isinstance(preds[0], dict):
                expected_disease = preds[0].get("disease")

        if not expected_disease or str(expected_disease).lower() in {"healthy", "unknown", "none"}:
            return 0.7  # Not a disease-focused query; neutral score

        disease_clean = str(expected_disease).lower().strip()
        cand_text = (top_cand.get("text") or top_cand.get("fact") or "").lower()

        meta = top_cand.get("metadata") or {}
        doc_meta = meta.get("document_metadata") or top_cand.get("document_metadata") or {}
        cand_disease = str(
            meta.get("disease")
            or doc_meta.get("disease")
            or meta.get("subject")
            or meta.get("object")
            or ""
        ).lower()

        # Exact match in candidate disease metadata or text
        if disease_clean in cand_disease or disease_clean in cand_text:
            return 1.0

        # Partial token match (e.g. "early blight" -> "blight")
        disease_tokens = [t for t in re.findall(r"\b\w+\b", disease_clean) if len(t) > 3]
        if disease_tokens:
            matches = sum(1 for t in disease_tokens if t in cand_text or t in cand_disease)
            if matches == len(disease_tokens):
                return 0.9
            if matches > 0:
                return 0.6

        # Candidate belongs to an explicitly different specific disease
        if cand_disease and cand_disease not in {"general", "none", ""}:
            return 0.1

        # Check if matched in subsequent candidates
        if disease_clean in all_text:
            return 0.4

        return 0.1


    def _eval_context_match(
        self, top_cand: dict[str, Any], all_text: str, ctx: dict[str, Any]
    ) -> float:
        """Evaluate whether evidence aligns with optional context (soil, weather, stage)."""
        soil = ctx.get("soil")
        weather = ctx.get("weather")
        growth_stage = ctx.get("growth_stage")

        # If no farm context was specified, neutral score
        if not soil and not weather and not growth_stage:
            return 1.0

        score = 0.7
        cand_text = (top_cand.get("text") or top_cand.get("fact") or "").lower()

        # Weather / humidity context
        if weather and isinstance(weather, dict):
            if float(weather.get("humidity", 0)) > 70 or weather.get("rainfall", 0):
                if any(w in cand_text for w in ["humid", "rain", "moist", "wet", "water"]):
                    score += 0.2

        # Soil context
        if soil and isinstance(soil, dict):
            if any(w in cand_text for w in ["soil", "ph", "drainage", "loam", "clay", "sand"]):
                score += 0.1

        return min(1.0, score)

    def _eval_source_quality(self, top_candidates: list[dict[str, Any]]) -> float:
        """Evaluate evidence provenance and source verification quality."""
        if not top_candidates:
            return 0.0

        verified_count = 0
        for cand in top_candidates:
            meta = cand.get("metadata") or {}
            prov = meta.get("provenance") or cand.get("provenance") or {}

            has_doc = bool(prov.get("document_id") or meta.get("document_id"))
            has_src = bool(prov.get("source") or meta.get("source"))
            has_org = bool(prov.get("organization") or meta.get("organization"))
            has_graph = bool(meta.get("relationship") or cand.get("relationship"))

            if (has_doc and has_src) or has_graph:
                verified_count += 1
                if has_org:
                    verified_count += 0.2

        return min(1.0, verified_count / len(top_candidates))
