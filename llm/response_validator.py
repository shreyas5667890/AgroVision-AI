"""
Response Validator for AgroVision AI LLM Evidence Synthesis.

Enforces schema compliance, closed-world grounding, confidence bounds,
citation mapping integrity, and zero-hallucination constraints on generated responses.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger("agrovision.llm.validator")


class ResponseValidator:
    """
    Validates LLM-generated agricultural responses against strict closed-world
    grounding rules, schema requirements, and upstream verified context.
    """

    REQUIRED_KEYS: tuple[str, ...] = (
        "crop",
        "predicted_disease",
        "confidence",
        "alternative_predictions",
        "explanation",
        "symptoms",
        "cause",
        "why_it_may_occur",
        "treatment",
        "prevention",
        "crop_management",
        "uncertainty",
        "evidence",
    )

    @classmethod
    def clean_json_string(cls, raw: str) -> str:
        """Strip markdown code fences and extraneous preambles from LLM output."""
        cleaned = raw.strip()
        # Strip ```json ... ``` or ``` ... ```
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        return cleaned

    def validate(
        self,
        raw_response: str,
        verified_context: dict[str, Any],
        ml_prediction: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str], dict[str, Any] | None]:
        """
        Comprehensive validation of the LLM response against grounding constraints.

        Args:
            raw_response: Raw text string returned by LLM.
            verified_context: Phase 9 VerifiedContext dictionary.
            ml_prediction: Upstream model prediction dictionary.

        Returns:
            Tuple of (is_valid, errors_list, parsed_dict_or_none)
        """
        errors: list[str] = []

        # 1. Parse JSON
        cleaned = self.clean_json_string(raw_response)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return False, [f"JSONDecodeError: Invalid JSON syntax - {exc}"], None

        if not isinstance(data, dict):
            return False, ["Root JSON structure must be a dictionary/object."], None

        # 2. Schema: Required Keys
        for key in self.REQUIRED_KEYS:
            if key not in data:
                errors.append(f"Schema error: Missing required key '{key}'")

        if errors:
            return False, errors, data

        # 3. Schema: Field Types & Bounds
        # Crop
        if not isinstance(data.get("crop"), str) or not data["crop"].strip():
            errors.append("Schema error: 'crop' must be a non-empty string.")

        # Confidence bounds [0.0, 1.0]
        conf = data.get("confidence")
        if conf is not None:
            if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
                errors.append(f"Bounds error: 'confidence' must be a float between 0.0 and 1.0, got {conf}")

        # Alternative predictions
        alts = data.get("alternative_predictions")
        if not isinstance(alts, list):
            errors.append("Schema error: 'alternative_predictions' must be a list.")
        else:
            for i, alt in enumerate(alts):
                if not isinstance(alt, dict):
                    errors.append(f"Schema error: alternative_prediction[{i}] must be an object.")
                else:
                    alt_conf = alt.get("confidence")
                    if alt_conf is not None and (not isinstance(alt_conf, (int, float)) or not (0.0 <= float(alt_conf) <= 1.0)):
                        errors.append(f"Bounds error: alternative_prediction[{i}] confidence must be in [0.0, 1.0]")

        # Lists: symptoms, prevention, crop_management, treatment, evidence
        for list_key in ("symptoms", "prevention", "crop_management", "treatment", "evidence"):
            if not isinstance(data.get(list_key), list):
                errors.append(f"Schema error: '{list_key}' must be a list.")

        # Uncertainty
        if not isinstance(data.get("uncertainty"), str):
            errors.append("Schema error: 'uncertainty' must be a string.")

        # 4. Insufficient Evidence Consistency Check
        is_insufficient = (
            verified_context.get("status") == "insufficient_evidence"
            or not verified_context.get("verified_evidence")
        )

        if is_insufficient:
            if data.get("treatment"):
                errors.append(
                    "Grounding violation: VerifiedContext indicates insufficient evidence, "
                    "but 'treatment' contains items. Treatments must NOT be generated from memory."
                )
            if data.get("symptoms"):
                errors.append(
                    "Grounding violation: VerifiedContext indicates insufficient evidence, "
                    "but 'symptoms' contains items. Symptoms must NOT be generated from memory."
                )
            if "insufficient" not in data.get("uncertainty", "").lower() and "no verified" not in data.get("uncertainty", "").lower():
                errors.append(
                    "Grounding violation: Insufficient evidence condition requires explicit statement "
                    "in 'uncertainty' acknowledging lack of verified evidence."
                )

        # 5. Evidence Grounding & Zero-Hallucination Verification
        verified_items = verified_context.get("verified_evidence") or []
        verified_corpus = " ".join([
            f"{item.get('content', '')} {item.get('text', '')} {item.get('fact', '')} {item.get('source', '')}"
            for item in verified_items
        ]).lower()

        # Validate treatments & chemicals
        treatments = data.get("treatment") or []
        for i, tr in enumerate(treatments):
            if not isinstance(tr, dict):
                errors.append(f"Schema error: treatment[{i}] must be an object.")
                continue

            chem = tr.get("chemical")
            if chem and isinstance(chem, str) and chem.strip():
                clean_chem = chem.strip().lower()
                # If chemical is a specific name (not generic null/none/n/a)
                if clean_chem not in ("none", "n/a", "unknown", "null", "not specified"):
                    # Check if chemical appears in verified evidence
                    tokens = [t for t in re.split(r"[\s\-_/]+", clean_chem) if len(t) > 3]
                    found = any(tok in verified_corpus for tok in tokens) if tokens else (clean_chem in verified_corpus)
                    if not found and verified_corpus:
                        errors.append(
                            f"Hallucination violation: Recommended chemical '{chem}' in treatment[{i}] "
                            "is not mentioned in any verified evidence document."
                        )

            # Check dosage hallucination: if specific dosage provided, check if numbers appear in text
            dosage = tr.get("dosage")
            if dosage and isinstance(dosage, str):
                d_lower = dosage.lower()
                # Accept standard unstated phrasing
                if not any(phrase in d_lower for phrase in ("not specified", "unknown", "n/a", "consult", "field")):
                    # Extract digits/metrics
                    numbers = re.findall(r"\d+(?:\.\d+)?", dosage)
                    if numbers:
                        matched_nums = [n for n in numbers if n in verified_corpus]
                        if not matched_nums and verified_corpus:
                            errors.append(
                                f"Hallucination violation: Specific dosage '{dosage}' in treatment[{i}] "
                                "contains metrics not found in verified evidence text."
                            )

        # Validate cause / pathogen
        cause = data.get("cause")
        if cause and isinstance(cause, str) and verified_corpus:
            c_clean = cause.strip().lower()
            if c_clean not in ("none", "n/a", "unknown", "not specified"):
                tokens = [t for t in re.split(r"[\s\-_/()]+", c_clean) if len(t) > 4]
                if tokens:
                    found_cause = any(tok in verified_corpus for tok in tokens)
                    if not found_cause:
                        errors.append(
                            f"Hallucination violation: Pathogen cause '{cause}' is not supported by verified evidence text."
                        )

        # 6. Traceable Evidence Citations
        citations = data.get("evidence") or []
        verified_sources = {
            (item.get("source") or "").strip().lower()
            for item in verified_items
        }
        verified_doc_ids = {
            str(item.get("document_id") or "").strip().lower()
            for item in verified_items
        }

        for i, cit in enumerate(citations):
            if not isinstance(cit, dict):
                errors.append(f"Schema error: evidence[{i}] must be an object.")
                continue
            cit_source = (cit.get("source") or "").strip().lower()
            cit_doc_id = str(cit.get("document_id") or "").strip().lower()

            if verified_items:
                matched = False
                if cit_source and any(s in cit_source or cit_source in s for s in verified_sources if s):
                    matched = True
                if cit_doc_id and cit_doc_id in verified_doc_ids:
                    matched = True
                if not matched and not cit.get("content"):
                    errors.append(
                        f"Citation error: evidence[{i}] references source '{cit.get('source')}' "
                        "which cannot be mapped to any verified evidence item."
                    )

        # 7. Preserved Conflict Verification
        conflicts = verified_context.get("conflicts") or []
        if conflicts and not is_insufficient:
            unc = data.get("uncertainty", "").lower()
            if not any(w in unc for w in ("conflict", "discrepan", "inconsisten", "differ", "contradict", "varied")):
                errors.append(
                    "Conflict handling violation: VerifiedContext contains detected conflicts, "
                    "but 'uncertainty' does not mention conflicting or differing recommendations."
                )

        is_valid = len(errors) == 0
        return is_valid, errors, data
