"""
LLM Evidence Synthesis and Structured Response Generation Package for AgroVision AI.

Phase 10: Closed-world, evidence-grounded generation adhering strictly to
upstream verified evidence, model predictions, and zero-hallucination policies.
"""

from __future__ import annotations

from llm.advisory_service import AgriculturalAdvisoryService, get_advisory_service
from llm.generator import LLMResponseGenerator
from llm.models import (
    EvidenceReference,
    MLPredictionContext,
    StructuredAgriculturalResponse,
    TreatmentItem,
)
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import (
    BaseLLMProvider,
    GoogleGenAIProvider,
    MockLLMProvider,
    get_llm_provider,
)
from llm.response_validator import ResponseValidator

__all__ = [
    "BaseLLMProvider",
    "GoogleGenAIProvider",
    "MockLLMProvider",
    "get_llm_provider",
    "ResponseValidator",
    "LLMResponseGenerator",
    "AgriculturalAdvisoryService",
    "get_advisory_service",
    "TreatmentItem",
    "EvidenceReference",
    "MLPredictionContext",
    "StructuredAgriculturalResponse",
    "SYSTEM_PROMPT",
    "build_synthesis_prompt",
]
