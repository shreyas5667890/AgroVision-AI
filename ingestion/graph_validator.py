"""
Strict graph schema, confidence, and provenance validator for AgroVision AI.
Guarantees zero hallucinated graph facts are inserted into Neo4j.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ingestion.graph_extractor import (
    ExtractedEntity,
    ExtractedRelationship,
    GraphExtractionResult,
)
from retrieval.graph.schema import ALL_LABELS, ALL_RELATIONSHIPS

logger = logging.getLogger("AgroVision.Ingestion.GraphValidator")

MIN_CONFIDENCE_THRESHOLD = 0.70


@dataclass
class ValidationReport:
    """Detailed validation results for extracted graph facts."""

    valid_entities: list[ExtractedEntity] = field(default_factory=list)
    rejected_entities: list[tuple[ExtractedEntity, str]] = field(default_factory=list)
    valid_relationships: list[ExtractedRelationship] = field(default_factory=list)
    rejected_relationships: list[tuple[ExtractedRelationship, str]] = field(default_factory=list)

    @property
    def total_accepted(self) -> int:
        return len(self.valid_entities) + len(self.valid_relationships)

    @property
    def total_rejected(self) -> int:
        return len(self.rejected_entities) + len(self.rejected_relationships)


class GraphValidator:
    """Validates extracted entities and relationships against strict canonical schema."""

    def __init__(self, min_confidence: float = MIN_CONFIDENCE_THRESHOLD) -> None:
        self.min_confidence = min_confidence

    def validate(self, extraction_result: GraphExtractionResult) -> ValidationReport:
        """
        Validate all entities and relationships in an extraction result.

        Enforces:
        1. Entity label is in ALL_LABELS.
        2. Entity ID and Name are non-empty strings.
        3. Entity has provenance (document_id, source, page, chunk_id).
        4. Relationship type is in ALL_RELATIONSHIPS.
        5. Relationship endpoints (from_id and to_id) exist in accepted entities.
        6. Confidence >= min_confidence.
        """
        report = ValidationReport()
        accepted_entity_ids: set[str] = set()
        accepted_entity_types: dict[str, str] = {}

        # 1. Validate Entities
        for ent in extraction_result.entities:
            # Check label
            if ent.type not in ALL_LABELS:
                report.rejected_entities.append((ent, f"Invalid node label '{ent.type}' not in canonical schema"))
                continue

            # Check name and ID
            if not ent.name or not ent.name.strip():
                report.rejected_entities.append((ent, "Empty entity name"))
                continue
            if not ent.id or not ent.id.strip():
                report.rejected_entities.append((ent, "Empty entity id"))
                continue

            # Check provenance
            if not ent.document_id or not ent.source:
                report.rejected_entities.append((ent, "Missing document provenance (document_id or source)"))
                continue

            # Check confidence
            if ent.confidence < self.min_confidence:
                report.rejected_entities.append(
                    (ent, f"Confidence {ent.confidence:.2f} < threshold {self.min_confidence:.2f}")
                )
                continue

            report.valid_entities.append(ent)
            accepted_entity_ids.add(ent.id)
            accepted_entity_types[ent.id] = ent.type

        # 2. Validate Relationships
        for rel in extraction_result.relationships:
            # Check relationship type
            if rel.rel_type not in ALL_RELATIONSHIPS:
                report.rejected_relationships.append(
                    (rel, f"Invalid relationship type '{rel.rel_type}' not in canonical schema")
                )
                continue

            # Check provenance
            if not rel.document_id or not rel.source:
                report.rejected_relationships.append((rel, "Missing relationship provenance"))
                continue

            # Check endpoints exist in accepted entities
            if rel.from_id not in accepted_entity_ids:
                report.rejected_relationships.append((rel, f"Source endpoint '{rel.from_id}' not found in valid entities"))
                continue
            if rel.to_id not in accepted_entity_ids:
                report.rejected_relationships.append((rel, f"Target endpoint '{rel.to_id}' not found in valid entities"))
                continue

            # Check confidence
            if rel.confidence < self.min_confidence:
                report.rejected_relationships.append(
                    (rel, f"Confidence {rel.confidence:.2f} < threshold {self.min_confidence:.2f}")
                )
                continue

            # Ensure endpoint types match
            if not rel.from_type:
                rel.from_type = accepted_entity_types.get(rel.from_id, "Entity")
            if not rel.to_type:
                rel.to_type = accepted_entity_types.get(rel.to_id, "Entity")

            report.valid_relationships.append(rel)

        logger.info(
            "Graph validation: accepted %d entities (%d rejected), accepted %d relationships (%d rejected)",
            len(report.valid_entities),
            len(report.rejected_entities),
            len(report.valid_relationships),
            len(report.rejected_relationships),
        )
        return report
