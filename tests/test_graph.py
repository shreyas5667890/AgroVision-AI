"""
Tests for Agricultural Knowledge Graph (Neo4j).

Validates:
1. Schema, labels, constraints, and indexes.
2. Provenance attachment for all extracted facts.
3. Health check error handling and credential masking.
4. Idempotent import (Run 1 vs Run 2 produces identical counts).
5. All 5 required test cases:
   - Tomato -> Early Blight
   - Early Blight -> Alternaria solani
   - Early Blight -> symptoms
   - Early Blight -> treatments
   - Early Blight -> prevention
6. Unsupported disease handling ("Not found in trusted knowledge sources.").
7. Independent graph search output format and contents.
"""

from __future__ import annotations

import pytest

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.extractor import GraphExtractor, TRUSTED_DOCUMENTS
from retrieval.graph.importer import GraphImporter, InMemoryGraphStore
from retrieval.graph.retriever import GraphRetriever
from retrieval.graph.schema import (
    ALL_LABELS,
    ALL_RELATIONSHIPS,
    CONSTRAINTS,
    INDEXES,
    get_schema_summary,
)
from retrieval.graph_service import graph_health_check, graph_search, import_graph_data


class TestGraphSchema:
    """Validate schema definitions, labels, relationships, and constraints."""

    def test_schema_labels_and_relationships(self):
        summary = get_schema_summary()
        assert "Crop" in summary["node_labels"]
        assert "Disease" in summary["node_labels"]
        assert "Pathogen" in summary["node_labels"]
        assert "Symptom" in summary["node_labels"]
        assert "Treatment" in summary["node_labels"]
        assert "Chemical" in summary["node_labels"]
        assert "BiologicalControl" in summary["node_labels"]
        assert "Prevention" in summary["node_labels"]

        assert "HAS_DISEASE" in summary["relationship_types"]
        assert "CAUSED_BY" in summary["relationship_types"]
        assert "HAS_SYMPTOM" in summary["relationship_types"]
        assert "TREATED_WITH" in summary["relationship_types"]
        assert "PREVENTED_BY" in summary["relationship_types"]

    def test_constraints_and_indexes_defined(self):
        assert len(CONSTRAINTS) >= 8
        assert len(INDEXES) >= 2
        for c in CONSTRAINTS:
            assert "cypher" in c
            assert "IS UNIQUE" in c["cypher"]
        for idx in INDEXES:
            assert "cypher" in idx
            assert "INDEX" in idx["cypher"]


class TestFactExtractor:
    """Validate deterministic fact extraction from the 8 verified documents."""

    def test_extractor_populates_trusted_facts(self):
        extractor = GraphExtractor()
        data = extractor.extract_all()

        assert data["documents_inspected"] == 8
        assert len(data["nodes"]["crops"]) >= 6
        assert len(data["nodes"]["diseases"]) >= 7
        assert len(data["nodes"]["pathogens"]) >= 7
        assert len(data["relationships"]) >= 15

        # Verify unpopulated labels reported
        assert "GrowthStage" in data["unpopulated_labels"]
        assert "Region" in data["unpopulated_labels"]

    def test_provenance_integrity(self):
        extractor = GraphExtractor()
        data = extractor.extract_all()

        valid_doc_ids = set(TRUSTED_DOCUMENTS.keys())
        for rel in data["relationships"]:
            assert rel["document_id"] in valid_doc_ids, f"Invalid document_id: {rel['document_id']}"
            assert rel["source"].endswith(".pdf"), f"Invalid source filename: {rel['source']}"
            assert isinstance(rel["page"], int) and rel["page"] > 0, f"Invalid page: {rel['page']}"
            assert rel["organization"], f"Missing organization: {rel}"
            assert rel["evidence"], f"Missing evidence quote: {rel}"


class TestConnectionAndHealthCheck:
    """Validate Neo4j connection lifecycle and graceful error handling."""

    def test_credentials_masking(self):
        conn = Neo4jConnection(
            uri="bolt://neo4j:supersecret@localhost:7687",
            username="neo4j",
            password="supersecret",
        )
        assert "supersecret" not in conn.masked_uri
        assert "****" in conn.masked_uri

    def test_health_check_graceful_failure(self):
        # Point to an unreachable port to test graceful failure
        conn = Neo4jConnection(uri="bolt://127.0.0.1:59999")
        health = conn.health_check()
        assert health["connected"] is False
        assert "59999" in health["uri"]
        assert health["error"] is not None
        assert health["node_count"] == 0

    def test_service_health_check(self):
        health = graph_health_check()
        assert "connected" in health
        assert "database" in health
        assert "node_count" in health


class TestIdempotency:
    """Validate that repeated imports result in identical graph state."""

    def test_idempotent_import_counts(self):
        importer = GraphImporter()

        # First run
        run1 = importer.import_graph(clear_first=True)
        nodes_run1 = run1["total_nodes"]
        rels_run1 = run1["total_relationships"]

        assert nodes_run1 > 0
        assert rels_run1 > 0

        # Second run (without clearing)
        run2 = importer.import_graph(clear_first=False)
        nodes_run2 = run2["total_nodes"]
        rels_run2 = run2["total_relationships"]

        # Counts must match exactly: 0 duplicate nodes, 0 duplicate relationships
        assert nodes_run1 == nodes_run2, f"Node count mismatch: {nodes_run1} vs {nodes_run2}"
        assert rels_run1 == rels_run2, f"Relationship count mismatch: {rels_run1} vs {rels_run2}"


class TestRequiredTestCases:
    """Validate all 5 required agricultural test cases."""

    @classmethod
    def setup_class(cls):
        importer = GraphImporter()
        importer.import_graph(clear_first=False)
        cls.retriever = GraphRetriever(
            connection=importer.connection,
            in_memory_store=importer.in_memory_store,
        )

    def test_case_1_tomato_to_early_blight(self):
        """Case 1: Tomato -> Early Blight."""
        res = self.retriever.graph_search(crop="tomato", disease="Early Blight")
        assert res["crop"].lower() == "tomato"
        assert "early blight" in res["disease"].lower()

        # Find crop -> disease provenance
        provs = [p for p in res["provenance"] if p["source"] == "pop-vegetable.pdf"]
        assert len(provs) > 0
        assert any(p["page"] == 33 and p["document_id"] == "doc_69b1fe431995422c" for p in provs)

    def test_case_2_early_blight_to_alternaria_solani(self):
        """Case 2: Early Blight -> Alternaria solani."""
        res = self.retriever.graph_search(crop="tomato", disease="Early Blight")
        pathogens = res["pathogens"]
        assert len(pathogens) >= 1

        solani = next((p for p in pathogens if "alternaria solani" in p["name"].lower()), None)
        assert solani is not None
        assert solani["type"] == "fungus"
        assert solani["provenance"]["document_id"] == "doc_69b1fe431995422c"
        assert solani["provenance"]["source"] == "pop-vegetable.pdf"
        assert solani["provenance"]["page"] == 33

    def test_case_3_early_blight_to_symptoms(self):
        """Case 3: Early Blight -> Symptoms."""
        res = self.retriever.graph_search(crop="tomato", disease="Early Blight")
        symptoms = res["symptoms"]
        assert len(symptoms) >= 1
        assert any("concentric" in s["description"].lower() for s in symptoms)
        assert symptoms[0]["provenance"]["document_id"] == "doc_69b1fe431995422c"
        assert symptoms[0]["provenance"]["page"] == 33

    def test_case_4_early_blight_to_treatment(self):
        """Case 4: Early Blight -> Treatment and Chemicals."""
        res = self.retriever.graph_search(crop="tomato", disease="Early Blight")
        treatments = res["treatments"]
        assert len(treatments) >= 1
        t = treatments[0]
        assert "fungicide" in t["name"].lower() or "mancozeb" in t["description"].lower()
        assert any("mancozeb" in c.lower() or "copper" in c.lower() for c in t["chemicals"])
        assert t["provenance"]["document_id"] == "doc_69b1fe431995422c"
        assert t["provenance"]["page"] == 33

    def test_case_5_early_blight_to_prevention(self):
        """Case 5: Early Blight -> Prevention."""
        res = self.retriever.graph_search(crop="tomato", disease="Early Blight")
        preventions = res["prevention"]
        assert len(preventions) >= 1
        p = preventions[0]
        assert "seed" in p["description"].lower() or "rotation" in p["description"].lower()
        assert p["provenance"]["document_id"] == "doc_69b1fe431995422c"
        assert p["provenance"]["page"] == 33

    def test_unsupported_disease_reporting(self):
        """Unsupported diseases must NOT fabricate facts."""
        res = self.retriever.graph_search(crop="tomato", disease="Alien Moon Rot")
        assert res["status"] == "Not found in trusted knowledge sources."
        assert len(res["pathogens"]) == 0
        assert len(res["treatments"]) == 0

    def test_plantvillage_label_parsing_support(self):
        """Verify YOLOv8 label delimiter parsing works directly in graph_search."""
        res = self.retriever.graph_search(disease="Tomato___Early_blight")
        assert res["crop"].lower() == "tomato"
        assert "early blight" in res["disease"].lower()
        assert len(res["pathogens"]) >= 1
