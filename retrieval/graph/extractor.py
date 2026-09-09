"""
Dynamic Agricultural Knowledge Graph Extractor for AgroVision AI.

Extracts validated agricultural entities, relationships, and provenance dynamically
from discovered knowledge-base PDF documents using pattern extraction and LLM structured parsing.
Contains NO hardcoded per-document registries or fixed static facts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class GraphExtractor:
    """Dynamically extracts verified agricultural domain facts and provenance from PDFs."""

    def __init__(self, kb_dir: Path | str = "data/knowledge_base") -> None:
        self.kb_dir = Path(kb_dir).resolve()
        self.unpopulated_labels: list[str] = ["GrowthStage", "Region"]
        self._dynamic_extractor = None
        self._validator = None
        self._pdf_extractor = None

    @property
    def dynamic_extractor(self):
        if self._dynamic_extractor is None:
            from ingestion.graph_extractor import DynamicGraphExtractor
            self._dynamic_extractor = DynamicGraphExtractor()
        return self._dynamic_extractor

    @property
    def validator(self):
        if self._validator is None:
            from ingestion.graph_validator import GraphValidator
            self._validator = GraphValidator()
        return self._validator

    @property
    def pdf_extractor(self):
        if self._pdf_extractor is None:
            from ingestion.pdf_extractor import PDFExtractor
            self._pdf_extractor = PDFExtractor(enable_ocr=True)
        return self._pdf_extractor

    def extract_all(self) -> dict[str, Any]:
        """
        Dynamically scan knowledge base directory and extract structured graph facts.

        Returns:
            dict containing grouped 'nodes', 'relationships', 'documents_inspected',
            and 'unpopulated_labels'.
        """
        from ingestion.chunker import chunk_extracted_document
        from ingestion.scanner import scan_knowledge_base

        nodes: dict[str, list[dict[str, Any]]] = {
            "crops": [],
            "diseases": [],
            "pathogens": [],
            "symptoms": [],
            "treatments": [],
            "chemicals": [],
            "biocontrols": [],
            "preventions": [],
            "soils": [],
            "climates": [],
        }
        relationships: list[dict[str, Any]] = []

        label_to_group = {
            "Crop": "crops",
            "Disease": "diseases",
            "Pathogen": "pathogens",
            "Symptom": "symptoms",
            "Treatment": "treatments",
            "Chemical": "chemicals",
            "BiologicalControl": "biocontrols",
            "Prevention": "preventions",
            "Soil": "soils",
            "Climate": "climates",
        }

        unique_docs, _ = scan_knowledge_base(self.kb_dir)
        logger.info("GraphExtractor dynamically scanning %d PDF documents in %s...", len(unique_docs), self.kb_dir)

        seen_node_ids: set[str] = set()
        seen_rel_keys: set[str] = set()

        for doc in unique_docs:
            try:
                extracted_doc = self.pdf_extractor.extract_document(
                    pdf_path=doc.path,
                    relative_path=doc.relative_path,
                    document_id=doc.document_id,
                )
                chunks = chunk_extracted_document(extracted_doc)
                graph_res = self.dynamic_extractor.extract_from_chunks(chunks)
                val_report = self.validator.validate(graph_res)

                for ent in val_report.valid_entities:
                    group_name = label_to_group.get(ent.type)
                    if group_name and ent.id not in seen_node_ids:
                        seen_node_ids.add(ent.id)
                        node_payload = {
                            "id": ent.id,
                            "name": ent.name,
                            "document_id": ent.document_id,
                            "source": ent.source,
                            "page": ent.page,
                            "chunk_id": ent.chunk_id,
                            **ent.properties,
                        }
                        nodes[group_name].append(node_payload)

                for rel in val_report.valid_relationships:
                    rel_key = f"{rel.from_id}-[:{rel.rel_type}]->{rel.to_id}"
                    if rel_key not in seen_rel_keys:
                        seen_rel_keys.add(rel_key)
                        relationships.append({
                            "from_label": rel.from_type,
                            "from_id": rel.from_id,
                            "rel_type": rel.rel_type,
                            "to_label": rel.to_type,
                            "to_id": rel.to_id,
                            "document_id": rel.document_id,
                            "source": rel.source,
                            "page": rel.page,
                            "chunk_id": rel.chunk_id,
                            "organization": "Agricultural Extension / Research",
                            "evidence": rel.evidence,
                        })
            except Exception as exc:
                logger.error("Error dynamically extracting graph from '%s': %s", doc.filename, exc)

        return {
            "nodes": nodes,
            "relationships": relationships,
            "documents_inspected": len(unique_docs),
            "unpopulated_labels": self.unpopulated_labels,
        }
