"""
LLM Data Models and Response Containers for AgroVision AI.

Defines the structured representations for ML prediction context, verified evidence
references, treatment recommendations, and the top-level StructuredAgriculturalResponse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TreatmentItem:
    """Evidence-grounded treatment recommendation."""

    treatment: str
    chemical: str | None = None
    dosage: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment": self.treatment,
            "chemical": self.chemical,
            "dosage": self.dosage,
            "source": self.source,
        }


@dataclass
class EvidenceReference:
    """Traceable citation to verified retrieval evidence."""

    source: str
    document_id: str | None = None
    page: int | None = None
    content: str = ""
    source_type: list[str] = field(default_factory=list)
    candidate_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "document_id": self.document_id,
            "page": self.page,
            "content": self.content,
            "source_type": self.source_type,
            "candidate_id": self.candidate_id,
        }


@dataclass
class MLPredictionContext:
    """Encapsulates upstream ML model predictions and environmental features."""

    crop: str
    predicted_disease: str | None = None
    confidence: float | None = None
    alternative_predictions: list[dict[str, Any]] = field(default_factory=list)
    farm_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop": self.crop,
            "predicted_disease": self.predicted_disease,
            "confidence": self.confidence,
            "alternative_predictions": self.alternative_predictions,
            "farm_context": self.farm_context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLPredictionContext:
        crop = data.get("current_crop") or data.get("crop") or data.get("recommended_crop") or "Unknown"
        disease = data.get("detected_disease") or data.get("primary_disease") or data.get("predicted_disease") or data.get("disease")

        conf = data.get("confidence")
        if conf is not None:
            try:
                conf = float(conf)
            except (ValueError, TypeError):
                conf = None

        alts = data.get("alternative_predictions") or data.get("top_predictions") or data.get("disease_predictions") or []
        farm = {
            "soil": data.get("soil"),
            "weather": data.get("weather"),
            "location": data.get("location"),
            "season": data.get("season"),
            "growth_stage": data.get("growth_stage"),
        }
        return cls(
            crop=crop,
            predicted_disease=disease,
            confidence=conf,
            alternative_predictions=alts,
            farm_context=farm,
        )


class StructuredAgriculturalResponse(dict):
    """
    Structured, JSON-serializable evidence-grounded agricultural advisory response.

    Acts as a dictionary for Flask jsonify while providing property accessors
    for programmatic inspection and evaluation.
    """

    def __init__(
        self,
        crop: str = "",
        predicted_disease: str | None = None,
        confidence: float | None = None,
        alternative_predictions: list[dict[str, Any]] | None = None,
        explanation: str | None = None,
        symptoms: list[str] | None = None,
        cause: str | None = None,
        why_it_may_occur: str | None = None,
        treatment: list[dict[str, Any]] | None = None,
        prevention: list[str] | None = None,
        crop_management: list[str] | None = None,
        uncertainty: str = "",
        evidence: list[dict[str, Any]] | None = None,
        validation_status: str = "grounded",
        latency_ms: float = 0.0,
        errors: dict[str, str] | None = None,
        raw_generation: str | None = None,
    ) -> None:
        super().__init__(
            crop=crop,
            predicted_disease=predicted_disease,
            confidence=confidence,
            alternative_predictions=alternative_predictions or [],
            explanation=explanation,
            symptoms=symptoms or [],
            cause=cause,
            why_it_may_occur=why_it_may_occur,
            treatment=treatment or [],
            prevention=prevention or [],
            crop_management=crop_management or [],
            uncertainty=uncertainty,
            evidence=evidence or [],
            validation_status=validation_status,
            latency_ms=round(latency_ms, 2),
            errors=errors or {},
            raw_generation=raw_generation,
        )

    @property
    def crop(self) -> str:
        return self["crop"]

    @property
    def predicted_disease(self) -> str | None:
        return self["predicted_disease"]

    @property
    def confidence(self) -> float | None:
        return self["confidence"]

    @property
    def alternative_predictions(self) -> list[dict[str, Any]]:
        return self["alternative_predictions"]

    @property
    def explanation(self) -> str | None:
        return self["explanation"]

    @property
    def symptoms(self) -> list[str]:
        return self["symptoms"]

    @property
    def cause(self) -> str | None:
        return self["cause"]

    @property
    def why_it_may_occur(self) -> str | None:
        return self["why_it_may_occur"]

    @property
    def treatment(self) -> list[dict[str, Any]]:
        return self["treatment"]

    @property
    def prevention(self) -> list[str]:
        return self["prevention"]

    @property
    def crop_management(self) -> list[str]:
        return self["crop_management"]

    @property
    def uncertainty(self) -> str:
        return self["uncertainty"]

    @property
    def evidence(self) -> list[dict[str, Any]]:
        return self["evidence"]

    @property
    def validation_status(self) -> str:
        return self["validation_status"]

    @property
    def latency_ms(self) -> float:
        return self.get("latency_ms", 0.0)

    @property
    def errors(self) -> dict[str, str]:
        return self["errors"]
