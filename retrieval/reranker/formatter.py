"""
Candidate Validation and Text Formatting for Cross-Encoder Reranking.

Validates heterogeneous fused candidates (documents and graph facts) and converts
them into standardized, natural-language text representations for the Cross-Encoder.
"""

from __future__ import annotations

import re
from typing import Any

# Deterministic templates for converting canonical Knowledge Graph triples to natural language
RELATIONSHIP_TEMPLATES: dict[str, str] = {
    "CAUSED_BY": "{subject} is caused by {object}.",
    "HAS_DISEASE": "{subject} is affected by {object}.",
    "HAS_SYMPTOM": "{subject} exhibits symptom: {object}.",
    "TREATED_WITH": "{subject} is treated with {object}.",
    "PREVENTED_BY": "{subject} is prevented by {object}.",
    "USES_CHEMICAL": "{subject} uses chemical {object}.",
    "USES_BIOLOGICAL": "{subject} uses biological control {object}.",
}


def validate_candidate(candidate: Any) -> tuple[bool, str]:
    """
    Validate that a candidate contains valid identity and meaningful evidence.

    Returns:
        (is_valid, rejection_reason)
    """
    if not isinstance(candidate, dict):
        return False, "Candidate is not a dictionary"

    candidate_id = candidate.get("candidate_id")
    if not candidate_id or not str(candidate_id).strip():
        return False, "Missing or empty candidate_id"

    # Inspect sources
    source_type = candidate.get("source_type", [])
    if isinstance(source_type, str):
        source_type = [source_type]

    is_graph = "graph" in source_type or bool(
        candidate.get("fact")
        or (candidate.get("subject") and candidate.get("relationship") and candidate.get("object"))
    )

    if is_graph:
        fact = candidate.get("fact")
        if fact and isinstance(fact, str) and fact.strip():
            return True, ""
        subj = candidate.get("subject")
        rel = candidate.get("relationship")
        obj = candidate.get("object")
        if subj and rel and obj and str(subj).strip() and str(rel).strip() and str(obj).strip():
            return True, ""
        return False, "Graph candidate lacks both valid fact statement and canonical (subject, relationship, object) triple"

    # Document candidate validation
    text = candidate.get("text")
    if not text or not isinstance(text, str) or not text.strip():
        return False, "Document candidate lacks valid non-empty text"

    return True, ""


def format_candidate_text(candidate: dict[str, Any]) -> str:
    """
    Convert a candidate into clean natural-language text for Cross-Encoder scoring.

    Preserves original candidate fields without mutating evidence.
    """
    source_type = candidate.get("source_type", [])
    if isinstance(source_type, str):
        source_type = [source_type]

    is_graph = "graph" in source_type or bool(
        candidate.get("fact")
        or (candidate.get("subject") and candidate.get("relationship") and candidate.get("object"))
    )

    if is_graph:
        subj = candidate.get("subject")
        rel = candidate.get("relationship")
        obj = candidate.get("object")

        if subj and rel and obj:
            subj_str = str(subj).strip()
            rel_str = str(rel).strip().upper()
            obj_str = str(obj).strip()

            template = RELATIONSHIP_TEMPLATES.get(rel_str)
            if template:
                formatted = template.format(subject=subj_str, object=obj_str)
            else:
                rel_natural = rel_str.replace("_", " ").lower()
                formatted = f"{subj_str} {rel_natural} {obj_str}."

            return re.sub(r"\s+", " ", formatted).strip()

        fact = candidate.get("fact")
        if fact and isinstance(fact, str):
            clean_fact = fact.strip()
            if not clean_fact.endswith("."):
                clean_fact += "."
            return re.sub(r"\s+", " ", clean_fact).strip()

    # Document chunk text
    text = candidate.get("text") or ""
    return re.sub(r"\s+", " ", str(text)).strip()
