"""
Agricultural Advisory Service for AgroVision AI.

High-level integration layer connecting upstream Evidence Validation (Phase 9)
with LLM Evidence Synthesis and Structured Response Generation (Phase 10).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from llm.generator import LLMResponseGenerator
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from retrieval.evidence.models import VerifiedContext

logger = logging.getLogger("agrovision.llm.advisory")

_advisory_service_instance: AgriculturalAdvisoryService | None = None


class AgriculturalAdvisoryService:
    """
    End-to-end service for synthesizing verified agricultural advisories.
    """

    def __init__(self, generator: LLMResponseGenerator | None = None) -> None:
        self.generator = generator or LLMResponseGenerator()

    def generate_advisory(
        self,
        query: str | dict[str, Any],
        ml_predictions: dict[str, Any] | None = None,
        farm_context: dict[str, Any] | None = None,
        verified_context: dict[str, Any] | VerifiedContext | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Execute full pipeline from query/prediction to verified advisory response.

        Args:
            query: Natural language query string or structured dictionary.
            ml_predictions: Upstream ML crop and disease classifications.
            farm_context: Soil, weather, location, growth stage features.
            verified_context: Pre-computed Phase 9 VerifiedContext (optional).
            **kwargs: Extra parameters passed to validate_retrieval.

        Returns:
            dict[str, Any]: Full structured response with metadata.
        """
        start_time = time.perf_counter()

        # 1. Normalize query and context
        user_query_str = ""
        context_dict: dict[str, Any] = {}
        if isinstance(query, dict):
            context_dict.update(query)
            user_query_str = str(query.get("user_question") or query.get("query") or "")
        elif isinstance(query, str):
            user_query_str = query
            context_dict["user_question"] = query

        if farm_context:
            context_dict.update(farm_context)

        # 2. Extract ML context
        ml_dict: dict[str, Any] = dict(ml_predictions or {})
        crop = (
            ml_dict.get("current_crop")
            or ml_dict.get("crop")
            or ml_dict.get("recommended_crop")
            or context_dict.get("current_crop")
            or context_dict.get("crop")
            or "Unknown"
        )
        disease = (
            ml_dict.get("detected_disease")
            or ml_dict.get("primary_disease")
            or ml_dict.get("predicted_disease")
            or ml_dict.get("disease")
            or context_dict.get("primary_disease")
            or context_dict.get("disease")
        )
        confidence = ml_dict.get("confidence")

        ml_ctx = MLPredictionContext(
            crop=crop,
            predicted_disease=disease,
            confidence=float(confidence) if confidence is not None else None,
            alternative_predictions=ml_dict.get("alternative_predictions") or ml_dict.get("top_predictions") or [],
            farm_context={
                "soil": farm_context.get("soil") if farm_context else context_dict.get("soil"),
                "weather": farm_context.get("weather") if farm_context else context_dict.get("weather"),
                "location": farm_context.get("location") if farm_context else context_dict.get("location"),
                "season": farm_context.get("season") if farm_context else context_dict.get("season"),
                "growth_stage": farm_context.get("growth_stage") if farm_context else context_dict.get("growth_stage"),
            },
        )

        # 3. Retrieve and Validate Evidence (if not pre-supplied)
        if verified_context is None:
            from retrieval.evidence_service import validate_retrieval
            logger.info("Executing retrieval and evidence validation pipeline...")
            extra_kwargs = dict(kwargs)
            extra_kwargs.pop("crop", None)
            extra_kwargs.pop("disease", None)
            v_ctx = validate_retrieval(
                query=user_query_str or context_dict,
                crop=crop if crop != "Unknown" else None,
                disease=disease,
                **extra_kwargs,
            )
            v_dict = v_ctx.to_dict()
        elif isinstance(verified_context, VerifiedContext):
            v_dict = verified_context.to_dict()
        else:
            v_dict = verified_context

        # 4. Synthesize Grounded Response via LLM Generator
        logger.info("Synthesizing structured response with LLM generator...")
        response = self.generator.generate(
            ml_context=ml_ctx,
            verified_context=v_dict,
            user_query=user_query_str,
        )

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 5. Enrich with execution metadata
        out_dict = dict(response)
        out_dict["metadata"] = {
            "query": user_query_str,
            "evidence_status": v_dict.get("status", "unknown"),
            "verified_evidence_count": len(v_dict.get("verified_evidence") or []),
            "rejected_evidence_count": len(v_dict.get("rejected_evidence") or []),
            "conflicts_count": len(v_dict.get("conflicts") or []),
            "total_latency_ms": round(total_latency_ms, 2),
            "generation_latency_ms": response.latency_ms,
            "validation_status": response.validation_status,
        }

        return out_dict


def get_advisory_service() -> AgriculturalAdvisoryService:
    """Get or initialize singleton AgriculturalAdvisoryService."""
    global _advisory_service_instance
    if _advisory_service_instance is None:
        _advisory_service_instance = AgriculturalAdvisoryService()
    return _advisory_service_instance
