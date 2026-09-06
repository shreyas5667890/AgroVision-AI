"""
LLM Response Generator for AgroVision AI Evidence Synthesis.

Orchestrates prompt building, LLM inference, closed-world response validation,
bounded error-correction retries, latency instrumentation, and safe fallbacks.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import config
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import BaseLLMProvider, get_llm_provider
from llm.response_validator import ResponseValidator

logger = logging.getLogger("agrovision.llm.generator")


class LLMResponseGenerator:
    """
    Coordinates end-to-end evidence synthesis using validated context and ML predictions.
    """

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
        validator: ResponseValidator | None = None,
        max_attempts: int | None = None,
    ) -> None:
        self.provider = provider or get_llm_provider()
        self.validator = validator or ResponseValidator()
        self.max_attempts = (
            max_attempts
            if max_attempts is not None
            else getattr(config, "LLM_MAX_VALIDATION_ATTEMPTS", 2)
        )

    def generate(
        self,
        ml_context: MLPredictionContext | dict[str, Any],
        verified_context: dict[str, Any],
    ) -> StructuredAgriculturalResponse:
        """
        Synthesize a structured, evidence-grounded agricultural advisory response.

        Args:
            ml_context: Upstream ML predictions (crop, disease, confidence, alts, farm).
            verified_context: Phase 9 VerifiedContext dictionary.

        Returns:
            StructuredAgriculturalResponse: Validated advisory response.
        """
        start_time = time.perf_counter()

        if isinstance(ml_context, dict):
            ml_context = MLPredictionContext.from_dict(ml_context)

        base_prompt = build_synthesis_prompt(ml_context, verified_context)
        current_prompt = base_prompt

        last_raw_response: str = ""
        last_errors: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            logger.info("LLM synthesis attempt %d of %d", attempt, self.max_attempts)
            try:
                raw_response = self.provider.generate(
                    prompt=current_prompt,
                    system_prompt=SYSTEM_PROMPT,
                )
                last_raw_response = raw_response

                is_valid, errors, data = self.validator.validate(
                    raw_response=raw_response,
                    verified_context=verified_context,
                    ml_prediction=ml_context.to_dict(),
                )

                if is_valid and data is not None:
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                    logger.info("LLM synthesis successful on attempt %d (%.2f ms)", attempt, elapsed_ms)
                    return self._build_successful_response(data, elapsed_ms, raw_response)

                logger.warning("LLM response validation failed on attempt %d: %s", attempt, errors)
                last_errors = errors

                # Prepare correction prompt for retry
                if attempt < self.max_attempts:
                    current_prompt = (
                        f"{base_prompt}\n\n"
                        "=== CORRECTION REQUIRED: PREVIOUS ATTEMPT FAILED VALIDATION ===\n"
                        f"Your previous output had {len(errors)} validation failure(s):\n"
                        + "\n".join(f"- {err}" for err in errors)
                        + "\n\nPlease rectify these errors strictly. Remember: Zero hallucination, "
                        "do not invent treatments or chemicals, strictly follow the JSON schema."
                    )

            except Exception as exc:
                logger.error("Exception during LLM generation attempt %d: %s", attempt, exc)
                last_errors = [f"Provider execution error: {exc}"]

        # If retries exhausted without a valid response, return safe fallback
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.warning(
            "LLM validation attempts exhausted (%d attempts). Returning safe fallback response.",
            self.max_attempts,
        )
        return self._build_fallback_response(
            ml_context=ml_context,
            verified_context=verified_context,
            errors=last_errors,
            raw_text=last_raw_response,
            latency_ms=elapsed_ms,
        )

    def _build_successful_response(
        self,
        data: dict[str, Any],
        latency_ms: float,
        raw_generation: str,
    ) -> StructuredAgriculturalResponse:
        """Construct StructuredAgriculturalResponse from validated dictionary."""
        return StructuredAgriculturalResponse(
            crop=data.get("crop", "Unknown"),
            predicted_disease=data.get("predicted_disease"),
            confidence=data.get("confidence"),
            alternative_predictions=data.get("alternative_predictions") or [],
            explanation=data.get("explanation"),
            symptoms=data.get("symptoms") or [],
            cause=data.get("cause"),
            why_it_may_occur=data.get("why_it_may_occur"),
            treatment=data.get("treatment") or [],
            prevention=data.get("prevention") or [],
            crop_management=data.get("crop_management") or [],
            uncertainty=data.get("uncertainty", ""),
            evidence=data.get("evidence") or [],
            validation_status="grounded",
            latency_ms=latency_ms,
            errors={},
            raw_generation=raw_generation,
        )

    def _build_fallback_response(
        self,
        ml_context: MLPredictionContext,
        verified_context: dict[str, Any],
        errors: list[str],
        raw_text: str | None = None,
        latency_ms: float = 0.0,
    ) -> StructuredAgriculturalResponse:
        """
        Construct a conservative fallback response ensuring safety and zero hallucination.
        """
        # Map verified evidence items as fallback citations
        raw_evidence = verified_context.get("verified_evidence") or []
        fallback_evidence = [
            {
                "source": item.get("source", "Knowledge Base"),
                "document_id": item.get("document_id"),
                "page": item.get("page"),
                "content": item.get("content", ""),
                "source_type": item.get("source_type", ["verified"]),
            }
            for item in raw_evidence[:5]
        ]

        uncertainty_msg = (
            "Response generated via safety fallback because LLM synthesis failed validation. "
            "No unverified treatments or chemical dosages are provided."
        )
        if errors:
            uncertainty_msg += f" (Validation errors: {'; '.join(errors[:2])})"

        return StructuredAgriculturalResponse(
            crop=ml_context.crop,
            predicted_disease=ml_context.predicted_disease,
            confidence=ml_context.confidence,
            alternative_predictions=ml_context.alternative_predictions,
            explanation=None,
            symptoms=[],
            cause=None,
            why_it_may_occur=None,
            treatment=[],
            prevention=[],
            crop_management=[],
            uncertainty=uncertainty_msg,
            evidence=fallback_evidence,
            validation_status="fallback",
            latency_ms=latency_ms,
            errors={"validation_errors": "; ".join(errors)},
            raw_generation=raw_text,
        )
