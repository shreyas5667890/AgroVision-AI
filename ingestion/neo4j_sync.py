"""
Idempotent Neo4j Knowledge Graph synchronizer for AgroVision AI.
Supports live Neo4j database and InMemoryGraphStore fallback with provenance preservation.
"""

from __future__ import annotations

import logging
from typing import Any

from ingestion.graph_extractor import ExtractedEntity, ExtractedRelationship
from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.importer import InMemoryGraphStore
from retrieval.graph.schema import CONSTRAINTS, INDEXES
from retrieval.graph_service import get_graph_importer

logger = logging.getLogger("AgroVision.Ingestion.Neo4jSync")


class Neo4jSynchronizer:
    """Synchronizes extracted agricultural knowledge into Neo4j and in-memory stores."""

    def __init__(
        self,
        connection: Neo4jConnection | None = None,
        in_memory_store: InMemoryGraphStore | None = None,
    ) -> None:
        importer = get_graph_importer()
        self.connection = connection or importer.connection
        self.in_memory_store = in_memory_store or importer.in_memory_store

    def init_schema(self) -> dict[str, int]:
        """Apply schema constraints and indexes to live Neo4j."""
        applied_c = 0
        applied_i = 0
        if self.connection.is_connected():
            try:
                for c in CONSTRAINTS:
                    self.connection.execute_query(c["cypher"])
                    applied_c += 1
                for idx in INDEXES:
                    self.connection.execute_query(idx["cypher"])
                    applied_i += 1
            except Exception as exc:
                logger.warning("Error applying Neo4j constraints: %s", exc)
        return {"constraints": applied_c, "indexes": applied_i}

    def sync_knowledge(
        self,
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
    ) -> dict[str, Any]:
        """
        Merge validated entities and relationships into Neo4j with provenance tracking.
        Idempotent: duplicate calls do not create duplicate nodes or edges.
        """
        is_live = self.connection.is_connected()
        nodes_merged = 0
        rels_merged = 0

        # Step 1: Sync to live Neo4j if online
        if is_live:
            self.init_schema()

            # Merge Nodes
            for ent in entities:
                query = f"""
                MERGE (n:{ent.type} {{id: $id}})
                ON CREATE SET
                    n.name = $name,
                    n += $props,
                    n.created_at = timestamp()
                ON MATCH SET
                    n.name = $name,
                    n += $props,
                    n.updated_at = timestamp()
                """
                props = {
                    "document_id": ent.document_id,
                    "source": ent.source,
                    "page": ent.page,
                    "chunk_id": ent.chunk_id,
                    **ent.properties,
                }
                try:
                    self.connection.execute_query(
                        query,
                        {"id": ent.id, "name": ent.name, "props": props},
                    )
                    nodes_merged += 1
                except Exception as exc:
                    logger.debug("Error merging node '%s': %s", ent.id, exc)

            # Merge Relationships
            for rel in relationships:
                source_ref = f"{rel.source}:p.{rel.page}"
                query = f"""
                MATCH (a:{rel.from_type} {{id: $from_id}})
                MATCH (b:{rel.to_type} {{id: $to_id}})
                MERGE (a)-[r:{rel.rel_type}]->(b)
                ON CREATE SET
                    r.document_id = $doc_id,
                    r.source = $source,
                    r.page = $page,
                    r.chunk_id = $chunk_id,
                    r.evidence = $evidence,
                    r.confidence = $confidence,
                    r.sources = [$source_ref],
                    r.created_at = timestamp()
                ON MATCH SET
                    r.sources = CASE
                        WHEN NOT $source_ref IN coalesce(r.sources, [])
                        THEN coalesce(r.sources, []) + [$source_ref]
                        ELSE r.sources
                    END,
                    r.updated_at = timestamp()
                """
                try:
                    self.connection.execute_query(
                        query,
                        {
                            "from_id": rel.from_id,
                            "to_id": rel.to_id,
                            "doc_id": rel.document_id,
                            "source": rel.source,
                            "page": rel.page,
                            "chunk_id": rel.chunk_id,
                            "evidence": rel.evidence,
                            "confidence": rel.confidence,
                            "source_ref": source_ref,
                        },
                    )
                    rels_merged += 1
                except Exception as exc:
                    logger.debug("Error merging relationship '%s' -> '%s': %s", rel.from_id, rel.to_id, exc)

        # Step 2: Always sync to in_memory_store fallback
        for ent in entities:
            node_payload = {
                "id": ent.id,
                "name": ent.name,
                "document_id": ent.document_id,
                "source": ent.source,
                "page": ent.page,
                "chunk_id": ent.chunk_id,
                **ent.properties,
            }
            self.in_memory_store.merge_node(ent.type, node_payload)
            if not is_live:
                nodes_merged += 1

        for rel in relationships:
            rel_props = {
                "document_id": rel.document_id,
                "source": rel.source,
                "page": rel.page,
                "chunk_id": rel.chunk_id,
                "evidence": rel.evidence,
                "confidence": rel.confidence,
                **rel.properties,
            }
            try:
                self.in_memory_store.merge_relationship(
                    rel.from_type,
                    rel.from_id,
                    rel.rel_type,
                    rel.to_type,
                    rel.to_id,
                    rel_props,
                )
                if not is_live:
                    rels_merged += 1
            except Exception as exc:
                logger.debug("In-memory rel merge note: %s", exc)

        logger.info(
            "Neo4j sync complete: %d nodes merged, %d relationships merged (live=%s)",
            nodes_merged,
            rels_merged,
            is_live,
        )
        return {
            "is_live": is_live,
            "nodes_merged": nodes_merged,
            "relationships_merged": rels_merged,
        }

    def delete_document_knowledge(self, document_id: str) -> dict[str, int]:
        """
        Remove relationships and knowledge associated exclusively with a document_id.
        """
        is_live = self.connection.is_connected()
        deleted_rels = 0

        if is_live:
            try:
                # Delete relationships belonging exclusively to this document
                res = self.connection.execute_query(
                    "MATCH ()-[r {document_id: $doc_id}]->() DELETE r RETURN count(r) as cnt",
                    {"doc_id": document_id},
                )
                if res and res[0].get("cnt"):
                    deleted_rels = int(res[0]["cnt"])
            except Exception as exc:
                logger.warning("Error deleting Neo4j edges for doc '%s': %s", document_id, exc)

        # In-memory store cleanup
        in_mem_keys = [
            k for k, v in self.in_memory_store.relationships.items()
            if v.get("document_id") == document_id
        ]
        for k in in_mem_keys:
            self.in_memory_store.relationships.pop(k, None)
            if not is_live:
                deleted_rels += 1

        logger.info("Deleted %d graph relationships for document_id '%s'", deleted_rels, document_id)
        return {"deleted_relationships": deleted_rels}

    def get_stats(self) -> dict[str, Any]:
        """Get live node and relationship counts."""
        is_live = self.connection.is_connected()
        if is_live:
            health = self.connection.health_check()
            return {
                "backend": "neo4j",
                "is_live": True,
                "node_count": health.get("node_count", 0),
                "relationship_count": health.get("relationship_count", 0),
            }
        return {
            "backend": "in_memory_fallback",
            "is_live": False,
            "node_count": self.in_memory_store.node_count,
            "relationship_count": self.in_memory_store.relationship_count,
        }
