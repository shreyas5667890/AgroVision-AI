"""
Test Suite for Phase 5: Graph RAG Retrieval Layer.

Validates independent Graph RAG retrieval against live Neo4j, query planning,
normalized evidence structures, provenance completeness, deduplication,
top_k limiting, crop isolation, graceful failure, and API endpoints.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

import config
from app import app
from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.models import GraphEvidence, GraphRAGResponse
from retrieval.graph.rag_retriever import GraphRAGRetriever
from retrieval.graph_rag_service import get_graph_rag_service, graph_retrieve


@pytest.fixture
def retriever() -> GraphRAGRetriever:
    """Fixture providing initialized GraphRAGRetriever."""
    return get_graph_rag_service()


@pytest.fixture
def client():
    """Fixture providing Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestGraphRAGConnection:
    """Validate Neo4j connection and service initialization."""

    def test_connection_and_service_init(self, retriever):
        assert retriever is not None
        assert retriever.connection.is_connected() is True
        res = retriever.retrieve("Tomato Early Blight", top_k=1)
        assert res.available is True
        assert isinstance(res, dict)
        assert "results" in res


class TestGraphRAGRetrievalPaths:
    """Validate all individual agricultural graph retrieval paths."""

    def test_crop_to_disease_retrieval(self, retriever):
        query = {
            "current_crop": "tomato",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
        }
        res = retriever.retrieve(query, top_k=10)
        assert res.available is True
        facts = res.results

        has_crop_disease = any(
            f["subject"].lower() == "tomato"
            and f["relationship"] == "HAS_DISEASE"
            and "early blight" in f["object"].lower()
            for f in facts
        )
        assert has_crop_disease, "Expected Tomato -> HAS_DISEASE -> Early Blight fact"

    def test_disease_to_pathogen_retrieval(self, retriever):
        query = {
            "current_crop": "tomato",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        pathogen_fact = next(
            (f for f in facts if "early blight" in f["subject"].lower() and f["relationship"] == "CAUSED_BY"),
            None,
        )
        assert pathogen_fact is not None, "Expected Early Blight -> CAUSED_BY -> Pathogen fact"
        assert "alternaria solani" in pathogen_fact["object"].lower()
        assert pathogen_fact.get("metadata", {}).get("pathogen_type") == "fungus"

    def test_disease_to_symptom_retrieval(self, retriever):
        query = {
            "current_crop": "tomato",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
            "question": "What symptoms should I look for?",
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        symptom_fact = next(
            (f for f in facts if "early blight" in f["subject"].lower() and f["relationship"] == "HAS_SYMPTOM"),
            None,
        )
        assert symptom_fact is not None, "Expected Early Blight -> HAS_SYMPTOM fact"
        assert "concentric" in symptom_fact["object"].lower()

    def test_disease_to_treatment_retrieval(self, retriever):
        query = {
            "current_crop": "tomato",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
            "question": "How do I treat early blight with chemicals?",
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        treatment_fact = next(
            (f for f in facts if "early blight" in f["subject"].lower() and f["relationship"] == "TREATED_WITH"),
            None,
        )
        assert treatment_fact is not None, "Expected Early Blight -> TREATED_WITH fact"

        chem_facts = [f for f in facts if f["relationship"] == "USES_CHEMICAL"]
        assert len(chem_facts) >= 1, "Expected Treatment -> USES_CHEMICAL fact"
        chem_names = [f["object"].lower() for f in chem_facts]
        assert any("mancozeb" in cn or "copper oxychloride" in cn for cn in chem_names)

    def test_disease_to_prevention_retrieval(self, retriever):
        query = {
            "current_crop": "tomato",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
            "question": "How can I prevent early blight?",
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        prev_fact = next(
            (f for f in facts if "early blight" in f["subject"].lower() and f["relationship"] == "PREVENTED_BY"),
            None,
        )
        assert prev_fact is not None, "Expected Early Blight -> PREVENTED_BY fact"
        assert "seed" in prev_fact["object"].lower() or "rotation" in prev_fact["object"].lower()

    def test_crop_to_soil_suitability(self, retriever):
        query = {
            "current_crop": "tomato",
            "soil": "well-drained loam",
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        soil_fact = next(
            (f for f in facts if f["subject"].lower() == "tomato" and f["relationship"] == "GROWS_IN"),
            None,
        )
        assert soil_fact is not None, "Expected Tomato -> GROWS_IN -> Soil fact"
        assert "loam" in soil_fact["object"].lower()

    def test_crop_to_climate_suitability(self, retriever):
        query = {
            "current_crop": "tomato",
            "climate": "warm temperate to subtropical",
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        climate_fact = next(
            (f for f in facts if f["subject"].lower() == "tomato" and f["relationship"] == "SUITABLE_FOR"),
            None,
        )
        assert climate_fact is not None, "Expected Tomato -> SUITABLE_FOR -> Climate fact"
        assert "warm" in climate_fact["object"].lower() or "temperate" in climate_fact["object"].lower()


class TestGraphRAGMissingEntities:
    """Validate that unrepresented entities return empty results gracefully without hallucinations."""

    def test_missing_entity_rice_brown_spot(self, retriever):
        query = {
            "current_crop": "rice",
            "disease_predictions": [{"disease": "Brown Spot", "confidence": 0.90}],
        }
        res = retriever.retrieve(query, top_k=10)
        assert res.available is True
        assert res.count == 0
        assert res.results == []

    def test_missing_entity_potato_late_blight_climate(self, retriever):
        res = retriever.retrieve("Potato Late Blight climate conditions", top_k=10)
        assert res.available is True
        assert res.count == 0
        assert res.results == []


class TestGraphRAGNormalizationAndIntegrity:
    """Validate normalized data structure, provenance, and deduplication."""

    def test_normalized_evidence_structure(self, retriever):
        res = retriever.retrieve("Tomato Early Blight treatment", top_k=5)
        assert res.available is True
        assert len(res.results) > 0

        for fact in res.results:
            assert isinstance(fact, dict)
            assert fact["type"] == "graph_fact"
            assert "subject" in fact and isinstance(fact["subject"], str)
            assert "relationship" in fact and isinstance(fact["relationship"], str)
            assert "object" in fact and isinstance(fact["object"], str)
            assert "source" in fact and isinstance(fact["source"], str)
            assert "provenance" in fact and isinstance(fact["provenance"], dict)

            # JSON serializability check
            serialized = json.dumps(fact)
            assert serialized is not None

    def test_provenance_fields_complete(self, retriever):
        res = retriever.retrieve("Tomato Early Blight treatment", top_k=5)
        for fact in res.results:
            prov = fact["provenance"]
            assert prov.get("document_id") is not None
            assert prov.get("source") is not None
            assert prov.get("page") is not None
            assert prov.get("organization") is not None
            assert prov.get("raw_evidence") is not None

    def test_deduplication(self, retriever):
        res = retriever.retrieve("Tomato Early Blight", top_k=20)
        seen = set()
        for fact in res.results:
            key = (
                fact["subject"].lower(),
                fact["relationship"],
                fact["object"].lower(),
                fact["provenance"].get("document_id"),
                fact["provenance"].get("page"),
            )
            assert key not in seen, f"Duplicate fact found: {key}"
            seen.add(key)

    def test_top_k_limiting(self, retriever):
        res_3 = retriever.retrieve("Tomato Early Blight", top_k=3)
        assert len(res_3.results) <= 3
        assert res_3.count <= 3

        res_1 = retriever.retrieve("Tomato Early Blight", top_k=1)
        assert len(res_1.results) == 1

    def test_current_crop_vs_recommended_crop_isolation(self, retriever):
        """Verify disease search strictly isolates current_crop from recommended_crop."""
        query = {
            "current_crop": "tomato",
            "recommended_crop": "onion",
            "disease_predictions": [{"disease": "Early Blight", "confidence": 0.94}],
        }
        res = retriever.retrieve(query, top_k=10)
        facts = res.results

        # Must find Tomato Early Blight
        assert any(f["subject"].lower() == "tomato" for f in facts)
        # Must NEVER search for Onion Early Blight
        assert not any(f["subject"].lower() == "onion" for f in facts)


class TestGraphRAGGracefulFailure:
    """Validate that connection failure fails gracefully without throwing unhandled exceptions."""

    def test_graceful_failure_when_neo4j_offline(self):
        # Create retriever with deliberately unreachable port and no fallback store
        bad_conn = Neo4jConnection(uri="bolt://127.0.0.1:59998")
        offline_retriever = GraphRAGRetriever(connection=bad_conn, in_memory_store=None)

        res = offline_retriever.retrieve("Tomato Early Blight", top_k=5)
        assert res.available is False
        assert res.error is not None
        assert res.results == []
        assert res.count == 0


class TestGraphRAGApiEndpoint:
    """Validate Flask REST API endpoint POST /api/graph-rag/retrieve."""

    def test_api_valid_query(self, client):
        payload = {
            "query": {
                "current_crop": "tomato",
                "disease_predictions": [{"disease": "Early Blight", "confidence": 0.94}],
                "soil": "well-drained loam",
                "climate": "warm temperate to subtropical",
            },
            "top_k": 5,
        }
        response = client.post("/api/graph-rag/retrieve", json=payload)
        assert response.status_code == 200
        data = response.get_json()
        assert data["available"] is True
        assert data["count"] > 0
        assert len(data["results"]) <= 5
        assert data["results"][0]["type"] == "graph_fact"

    def test_api_missing_query(self, client):
        response = client.post("/api/graph-rag/retrieve", json={})
        assert response.status_code == 400
        data = response.get_json()
        assert data["success"] is False
        assert "Missing query" in data["errors"][0]
