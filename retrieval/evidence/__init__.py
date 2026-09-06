"""
Evidence Validation Layer for AgroVision AI.

Provides deterministic quality control, contradiction detection, deduplication,
and structured context verification before downstream LLM synthesis.
"""

from retrieval.evidence.conflict_detector import ConflictDetector
from retrieval.evidence.deduplicator import EvidenceDeduplicator
from retrieval.evidence.models import (
    ConflictRecord,
    DuplicateRecord,
    ValidatedEvidenceItem,
    ValidationSummary,
    VerifiedContext,
)
from retrieval.evidence.validator import EvidenceValidator

__all__ = [
    "EvidenceValidator",
    "EvidenceDeduplicator",
    "ConflictDetector",
    "ValidatedEvidenceItem",
    "ConflictRecord",
    "DuplicateRecord",
    "ValidationSummary",
    "VerifiedContext",
]
