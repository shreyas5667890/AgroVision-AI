"""
Duplicate-Safe Idempotent Knowledge Graph Importer.

Imports validated agricultural nodes and relationships using Cypher MERGE
operations. Enforces unique constraints and guarantees that repeated imports
produce identical graph states without duplicate entities or edges.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.extractor import GraphExtractor
from retrieval.graph.schema import CONSTRAINTS, INDEXES

logger = logging.getLogger(__name__)


class InMemoryGraphStore:
    """In-memory graph store fallback for offline execution, testing, and CI."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}  # key: "{label}:{id}"
        self.relationships: dict[str, dict[str, Any]] = {}  # key: "{from_id}-{rel_type}->{to_id}"

    def clear(self) -> None:
        self.nodes.clear()
        self.relationships.clear()

    def merge_node(self, label: str, node_data: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Idempotently merge a node by label and id."""
        key = f"{label}:{node_data['id']}"
        created = False
        if key not in self.nodes:
            self.nodes[key] = {**node_data, "_label": label}
            created = True
        else:
            self.nodes[key].update(node_data)
        return created, self.nodes[key]

    def merge_relationship(
        self,
        from_label: str,
        from_id: str,
        rel_type: str,
        to_label: str,
        to_id: str,
        properties: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        """Idempotently merge a relationship between two nodes."""
        from_key = f"{from_label}:{from_id}"
        to_key = f"{to_label}:{to_id}"

        if from_key not in self.nodes or to_key not in self.nodes:
            raise ValueError(f"Cannot create relationship: one or both endpoints do not exist ({from_key} -> {to_key})")

        rel_key = f"{from_id}-[:{rel_type}]->{to_id}"
        created = False
        if rel_key not in self.relationships:
            self.relationships[rel_key] = {
                "from_id": from_id,
                "from_label": from_label,
                "rel_type": rel_type,
                "to_id": to_id,
                "to_label": to_label,
                **properties,
            }
            created = True
        else:
            # Preserve existing sources if different
            existing = self.relationships[rel_key]
            existing_sources = set(existing.get("sources", [f"{existing.get('source')}:p.{existing.get('page')}"]))
            new_source = f"{properties.get('source')}:p.{properties.get('page')}"
            existing_sources.add(new_source)
            existing["sources"] = list(existing_sources)
            existing.update({k: v for k, v in properties.items() if k != "sources"})

        return created, self.relationships[rel_key]

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def relationship_count(self) -> int:
        return len(self.relationships)


class GraphImporter:
    """Imports extracted agricultural facts into Neo4j with duplicate safety."""

    def __init__(
        self,
        connection: Neo4jConnection | None = None,
        use_fallback: bool = True,
    ) -> None:
        self.connection = connection or Neo4jConnection()
        self.use_fallback = use_fallback
        self.in_memory_store = InMemoryGraphStore()
        self.is_live = False

    def init_schema(self) -> dict[str, Any]:
        """Apply schema constraints and indexes to Neo4j if connected."""
        applied_constraints = 0
        applied_indexes = 0

        if self.connection.is_connected():
            try:
                for c in CONSTRAINTS:
                    self.connection.execute_query(c["cypher"])
                    applied_constraints += 1

                for idx in INDEXES:
                    self.connection.execute_query(idx["cypher"])
                    applied_indexes += 1

                logger.info(f"Initialized Neo4j schema: {applied_constraints} constraints, {applied_indexes} indexes.")
            except Exception as e:
                logger.warning(f"Error applying Neo4j schema constraints: {e}")

        return {
            "constraints_applied": applied_constraints,
            "indexes_applied": applied_indexes,
        }

    def import_graph(self, clear_first: bool = False) -> dict[str, Any]:
        """
        Execute duplicate-safe import of all verified agricultural facts.

        Returns statistics on nodes and relationships merged.
        """
        extractor = GraphExtractor()
        extracted = extractor.extract_all()
        return self.import_extracted_data(extracted, clear_first=clear_first)

    def import_extracted_data(
        self,
        extracted: dict[str, Any],
        clear_first: bool = False,
    ) -> dict[str, Any]:
        """
        Import arbitrary structured extracted nodes and relationships into Neo4j and fallback store.
        """
        start_time = time.time()
        nodes_data = extracted.get("nodes", {})
        relationships_data = extracted.get("relationships", [])

        stats = {
            "backend": "neo4j",
            "connected": False,
            "nodes_merged": 0,
            "relationships_merged": 0,
            "total_nodes": 0,
            "total_relationships": 0,
            "duration_seconds": 0.0,
            "unpopulated_labels": extracted["unpopulated_labels"],
            "documents_inspected": extracted["documents_inspected"],
            "node_counts_by_type": {},
            "relationship_counts_by_type": {},
        }

        # Check if live Neo4j is available
        live_connected = self.connection.is_connected()
        self.is_live = live_connected
        stats["connected"] = live_connected

        if live_connected:
            stats["backend"] = "neo4j"
            self.init_schema()

            if clear_first:
                self.connection.execute_query("MATCH (n) DETACH DELETE n")

            # Import nodes by label
            label_map = {
                "crops": "Crop",
                "diseases": "Disease",
                "pathogens": "Pathogen",
                "symptoms": "Symptom",
                "treatments": "Treatment",
                "chemicals": "Chemical",
                "biocontrols": "BiologicalControl",
                "preventions": "Prevention",
                "soils": "Soil",
                "climates": "Climate",
            }

            for group_name, label in label_map.items():
                items = nodes_data.get(group_name, [])
                stats["node_counts_by_type"][label] = len(items)
                for item in items:
                    query = f"""
                    MERGE (n:{label} {{id: $id}})
                    ON CREATE SET n += $props, n.created_at = timestamp()
                    ON MATCH SET n += $props, n.updated_at = timestamp()
                    """
                    props = {k: v for k, v in item.items() if k != "id"}
                    self.connection.execute_query(query, {"id": item["id"], "props": props})
                    stats["nodes_merged"] += 1

            # Import relationships
            for rel in relationships_data:
                from_label = rel["from_label"]
                to_label = rel["to_label"]
                rel_type = rel["rel_type"]

                stats["relationship_counts_by_type"][rel_type] = (
                    stats["relationship_counts_by_type"].get(rel_type, 0) + 1
                )

                query = f"""
                MATCH (a:{from_label} {{id: $from_id}})
                MATCH (b:{to_label} {{id: $to_id}})
                MERGE (a)-[r:{rel_type}]->(b)
                ON CREATE SET
                    r.document_id = $doc_id,
                    r.source = $source,
                    r.page = $page,
                    r.organization = $org,
                    r.evidence = $evidence,
                    r.sources = [$source_ref],
                    r.created_at = timestamp()
                ON MATCH SET
                    r.updated_at = timestamp()
                """
                source_ref = f"{rel['source']}:p.{rel['page']}"
                self.connection.execute_query(query, {
                    "from_id": rel["from_id"],
                    "to_id": rel["to_id"],
                    "doc_id": rel["document_id"],
                    "source": rel["source"],
                    "page": rel["page"],
                    "org": rel["organization"],
                    "evidence": rel.get("evidence", ""),
                    "source_ref": source_ref,
                })
                stats["relationships_merged"] += 1

            # Get exact graph counts from Neo4j
            health = self.connection.health_check()
            stats["total_nodes"] = health.get("node_count", stats["nodes_merged"])
            stats["total_relationships"] = health.get("relationship_count", stats["relationships_merged"])

        # Also populate in-memory store (for testing, fallback, and offline support)
        if clear_first:
            self.in_memory_store.clear()

        label_map = {
            "crops": "Crop",
            "diseases": "Disease",
            "pathogens": "Pathogen",
            "symptoms": "Symptom",
            "treatments": "Treatment",
            "chemicals": "Chemical",
            "biocontrols": "BiologicalControl",
            "preventions": "Prevention",
            "soils": "Soil",
            "climates": "Climate",
        }

        for group_name, label in label_map.items():
            items = nodes_data.get(group_name, [])
            if not live_connected:
                stats["node_counts_by_type"][label] = len(items)
            for item in items:
                self.in_memory_store.merge_node(label, item)
                if not live_connected:
                    stats["nodes_merged"] += 1

        for rel in relationships_data:
            from_label = rel["from_label"]
            to_label = rel["to_label"]
            rel_type = rel["rel_type"]

            if not live_connected:
                stats["relationship_counts_by_type"][rel_type] = (
                    stats["relationship_counts_by_type"].get(rel_type, 0) + 1
                )

            props = {
                "document_id": rel["document_id"],
                "source": rel["source"],
                "page": rel["page"],
                "organization": rel["organization"],
                "evidence": rel.get("evidence", ""),
            }
            self.in_memory_store.merge_relationship(
                from_label, rel["from_id"], rel_type, to_label, rel["to_id"], props
            )
            if not live_connected:
                stats["relationships_merged"] += 1

        if not live_connected:
            stats["backend"] = "in_memory_fallback"
            stats["total_nodes"] = self.in_memory_store.node_count
            stats["total_relationships"] = self.in_memory_store.relationship_count

        stats["duration_seconds"] = round(time.time() - start_time, 4)
        return stats
