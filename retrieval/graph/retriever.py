"""
Agricultural Knowledge Graph Retriever.

Executes structured subgraph queries for crop and disease relationships.
Returns validated pathogens, symptoms, treatments, preventions, and provenance
without combining with vector (ChromaDB) or keyword (BM25) search.
"""

from __future__ import annotations

import logging
from typing import Any

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.importer import InMemoryGraphStore
from retrieval.query_builder import normalize_crop, parse_disease_label

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Retrieves structured agricultural facts from the Knowledge Graph."""

    def __init__(
        self,
        connection: Neo4jConnection | None = None,
        in_memory_store: InMemoryGraphStore | None = None,
    ) -> None:
        self.connection = connection or Neo4jConnection()
        self.in_memory_store = in_memory_store

    def graph_search(
        self,
        crop: str | None = None,
        disease: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """
        Retrieve structured domain relationships for a given crop and/or disease.

        Returns structured graph entities and exact document provenance.
        """
        # Normalize crop name using project's canonical normalizer
        canonical_crop = normalize_crop(crop) if crop else None

        # Parse and normalize disease if provided with crop prefix (e.g. 'Tomato___Early_blight')
        target_disease = disease
        if disease:
            parsed_crop, parsed_dis = parse_disease_label(disease)
            if parsed_crop != "unknown" and not canonical_crop:
                canonical_crop = normalize_crop(parsed_crop)
            target_disease = parsed_dis

        # Check if live Neo4j is reachable
        if self.connection.is_connected():
            return self._search_neo4j(canonical_crop, target_disease, limit)
        elif self.in_memory_store is not None:
            return self._search_in_memory(canonical_crop, target_disease, limit)
        else:
            return {
                "crop": canonical_crop or "unknown",
                "disease": target_disease or "unknown",
                "pathogens": [],
                "symptoms": [],
                "treatments": [],
                "prevention": [],
                "soils": [],
                "climates": [],
                "provenance": [],
                "status": "Knowledge Graph service unavailable (offline)",
            }

    def _search_neo4j(
        self,
        crop: str | None,
        disease: str | None,
        limit: int,
    ) -> dict[str, Any]:
        """Execute Cypher query against live Neo4j instance."""
        cypher = """
        MATCH (c:Crop)
        WHERE ($crop IS NULL OR toLower(c.id) = toLower($crop) OR toLower(c.name) = toLower($crop))
        OPTIONAL MATCH (c)-[r_dis:HAS_DISEASE]->(d:Disease)
        WHERE ($disease IS NULL OR toLower(d.name) CONTAINS toLower($disease))
        OPTIONAL MATCH (d)-[r_path:CAUSED_BY]->(p:Pathogen)
        OPTIONAL MATCH (d)-[r_symp:HAS_SYMPTOM]->(s:Symptom)
        OPTIONAL MATCH (d)-[r_treat:TREATED_WITH]->(t:Treatment)
        OPTIONAL MATCH (t)-[r_chem:USES_CHEMICAL]->(ch:Chemical)
        OPTIONAL MATCH (t)-[r_bio:USES_BIOCONTROL]->(b:BiologicalControl)
        OPTIONAL MATCH (d)-[r_prev:PREVENTED_BY]->(pr:Prevention)
        OPTIONAL MATCH (c)-[r_soil:GROWS_IN]->(so:Soil)
        OPTIONAL MATCH (c)-[r_clim:SUITABLE_FOR]->(cl:Climate)
        RETURN
            c.name AS crop_name,
            d.name AS disease_name,
            r_dis.document_id AS dis_doc_id,
            r_dis.source AS dis_source,
            r_dis.page AS dis_page,
            p.name AS pathogen_name,
            p.type AS pathogen_type,
            r_path.document_id AS pathogen_doc_id,
            r_path.source AS pathogen_source,
            r_path.page AS pathogen_page,
            s.description AS symptom_desc,
            r_symp.document_id AS symptom_doc_id,
            r_symp.source AS symptom_source,
            r_symp.page AS symptom_page,
            t.name AS treatment_name,
            t.description AS treatment_desc,
            ch.name AS chemical_name,
            b.name AS biocontrol_name,
            r_treat.document_id AS treat_doc_id,
            r_treat.source AS treat_source,
            r_treat.page AS treat_page,
            pr.description AS prevention_desc,
            r_prev.document_id AS prev_doc_id,
            r_prev.source AS prev_source,
            r_prev.page AS prev_page,
            so.name AS soil_name,
            r_soil.document_id AS soil_doc_id,
            r_soil.source AS soil_source,
            r_soil.page AS soil_page,
            cl.name AS climate_name,
            r_clim.document_id AS clim_doc_id,
            r_clim.source AS clim_source,
            r_clim.page AS clim_page
        LIMIT $limit
        """
        rows = self.connection.execute_query(
            cypher,
            {"crop": crop, "disease": disease, "limit": limit * 5}
        )

        return self._format_results(crop, disease, rows)

    def _search_in_memory(
        self,
        crop: str | None,
        disease: str | None,
        limit: int,
    ) -> dict[str, Any]:
        """Search structured facts from in-memory graph fallback."""
        store = self.in_memory_store
        assert store is not None

        # Find matching crop node
        matched_crop_node = None
        if crop:
            for k, node in store.nodes.items():
                if node.get("_label") == "Crop":
                    if node.get("id") == crop.lower() or node.get("name", "").lower() == crop.lower():
                        matched_crop_node = node
                        break

        # Find matching disease node
        matched_disease_node = None
        if disease:
            for k, node in store.nodes.items():
                if node.get("_label") == "Disease":
                    if disease.lower() in node.get("name", "").lower():
                        matched_disease_node = node
                        break

        # Check if requested fact exists
        if disease and not matched_disease_node:
            return {
                "crop": crop or "unknown",
                "disease": disease,
                "pathogens": [],
                "symptoms": [],
                "treatments": [],
                "prevention": [],
                "soils": [],
                "climates": [],
                "provenance": [],
                "status": "Not found in trusted knowledge sources.",
            }

        pathogens: list[dict[str, Any]] = []
        symptoms: list[dict[str, Any]] = []
        treatments: list[dict[str, Any]] = []
        preventions: list[dict[str, Any]] = []
        soils: list[dict[str, Any]] = []
        climates: list[dict[str, Any]] = []
        provenances: list[dict[str, Any]] = []

        dis_id = matched_disease_node.get("id") if matched_disease_node else None
        crop_id = matched_crop_node.get("id") if matched_crop_node else None

        # Inspect relationships
        for rel_key, rel in store.relationships.items():
            # Provenance helper
            prov = {
                "document_id": rel.get("document_id"),
                "source": rel.get("source"),
                "page": rel.get("page"),
                "organization": rel.get("organization"),
                "evidence": rel.get("evidence"),
            }
            if prov["document_id"] and prov not in provenances:
                provenances.append(prov)

            # Pathogen
            if rel.get("rel_type") == "CAUSED_BY" and rel.get("from_id") == dis_id:
                path_node = store.nodes.get(f"Pathogen:{rel.get('to_id')}", {})
                pathogens.append({
                    "name": path_node.get("name"),
                    "scientific_name": path_node.get("scientific_name"),
                    "type": path_node.get("type"),
                    "provenance": prov,
                })

            # Symptom
            if rel.get("rel_type") == "HAS_SYMPTOM" and rel.get("from_id") == dis_id:
                symp_node = store.nodes.get(f"Symptom:{rel.get('to_id')}", {})
                symptoms.append({
                    "description": symp_node.get("description"),
                    "provenance": prov,
                })

            # Treatment
            if rel.get("rel_type") == "TREATED_WITH" and rel.get("from_id") == dis_id:
                treat_id = rel.get("to_id")
                treat_node = store.nodes.get(f"Treatment:{treat_id}", {})
                # Find linked chemicals
                chems = []
                for sub_rel in store.relationships.values():
                    if sub_rel.get("from_id") == treat_id and sub_rel.get("rel_type") == "USES_CHEMICAL":
                        ch_node = store.nodes.get(f"Chemical:{sub_rel.get('to_id')}", {})
                        chems.append(ch_node.get("name"))
                treatments.append({
                    "name": treat_node.get("name"),
                    "description": treat_node.get("description"),
                    "type": treat_node.get("treatment_type"),
                    "chemicals": chems,
                    "provenance": prov,
                })

            # Prevention
            if rel.get("rel_type") == "PREVENTED_BY" and rel.get("from_id") == dis_id:
                prev_node = store.nodes.get(f"Prevention:{rel.get('to_id')}", {})
                preventions.append({
                    "description": prev_node.get("description"),
                    "type": prev_node.get("practice_type"),
                    "provenance": prov,
                })

            # Soil & Climate
            if rel.get("rel_type") == "GROWS_IN" and rel.get("from_id") == crop_id:
                soil_node = store.nodes.get(f"Soil:{rel.get('to_id')}", {})
                soils.append({
                    "name": soil_node.get("name"),
                    "description": soil_node.get("description"),
                    "provenance": prov,
                })
            if rel.get("rel_type") == "SUITABLE_FOR" and rel.get("from_id") == crop_id:
                clim_node = store.nodes.get(f"Climate:{rel.get('to_id')}", {})
                climates.append({
                    "name": clim_node.get("name"),
                    "description": clim_node.get("description"),
                    "provenance": prov,
                })

        return {
            "crop": matched_crop_node.get("name") if matched_crop_node else crop,
            "disease": matched_disease_node.get("name") if matched_disease_node else disease,
            "pathogens": pathogens,
            "symptoms": symptoms,
            "treatments": treatments,
            "prevention": preventions,
            "soils": soils,
            "climates": climates,
            "provenance": provenances,
            "status": "Found in trusted knowledge sources." if (pathogens or symptoms or treatments) else "Not found in trusted knowledge sources.",
        }

    def _format_results(
        self,
        crop: str | None,
        disease: str | None,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate Cypher rows into structured response."""
        if not rows:
            return {
                "crop": crop or "unknown",
                "disease": disease or "unknown",
                "pathogens": [],
                "symptoms": [],
                "treatments": [],
                "prevention": [],
                "soils": [],
                "climates": [],
                "provenance": [],
                "status": "Not found in trusted knowledge sources.",
            }

        pathogens = []
        symptoms = []
        treatments = []
        preventions = []
        soils = []
        climates = []
        provenance = []

        crop_name = crop
        disease_name = disease

        for r in rows:
            if r.get("crop_name"):
                crop_name = r["crop_name"]
            if r.get("disease_name"):
                disease_name = r["disease_name"]

            if r.get("pathogen_name"):
                p_item = {
                    "name": r["pathogen_name"],
                    "type": r.get("pathogen_type"),
                    "provenance": {
                        "document_id": r.get("pathogen_doc_id"),
                        "source": r.get("pathogen_source"),
                        "page": r.get("pathogen_page"),
                    },
                }
                if p_item not in pathogens:
                    pathogens.append(p_item)

            if r.get("symptom_desc"):
                s_item = {
                    "description": r["symptom_desc"],
                    "provenance": {
                        "document_id": r.get("symptom_doc_id"),
                        "source": r.get("symptom_source"),
                        "page": r.get("symptom_page"),
                    },
                }
                if s_item not in symptoms:
                    symptoms.append(s_item)

            if r.get("treatment_name"):
                t_item = {
                    "name": r["treatment_name"],
                    "description": r.get("treatment_desc"),
                    "chemicals": [r["chemical_name"]] if r.get("chemical_name") else [],
                    "biocontrols": [r["biocontrol_name"]] if r.get("biocontrol_name") else [],
                    "provenance": {
                        "document_id": r.get("treat_doc_id"),
                        "source": r.get("treat_source"),
                        "page": r.get("treat_page"),
                    },
                }
                if t_item not in treatments:
                    treatments.append(t_item)

            if r.get("prevention_desc"):
                pr_item = {
                    "description": r["prevention_desc"],
                    "provenance": {
                        "document_id": r.get("prev_doc_id"),
                        "source": r.get("prev_source"),
                        "page": r.get("prev_page"),
                    },
                }
                if pr_item not in preventions:
                    preventions.append(pr_item)

            # Aggregate all relationship provenances
            for p_cand in [
                {"document_id": r.get("dis_doc_id"), "source": r.get("dis_source"), "page": r.get("dis_page")},
                {"document_id": r.get("pathogen_doc_id"), "source": r.get("pathogen_source"), "page": r.get("pathogen_page")},
                {"document_id": r.get("symptom_doc_id"), "source": r.get("symptom_source"), "page": r.get("symptom_page")},
                {"document_id": r.get("treat_doc_id"), "source": r.get("treat_source"), "page": r.get("treat_page")},
                {"document_id": r.get("prev_doc_id"), "source": r.get("prev_source"), "page": r.get("prev_page")},
                {"document_id": r.get("soil_doc_id"), "source": r.get("soil_source"), "page": r.get("soil_page")},
                {"document_id": r.get("clim_doc_id"), "source": r.get("clim_source"), "page": r.get("clim_page")},
            ]:
                if p_cand.get("document_id") and p_cand not in provenance:
                    provenance.append(p_cand)

        return {
            "crop": crop_name,
            "disease": disease_name,
            "pathogens": pathogens,
            "symptoms": symptoms,
            "treatments": treatments,
            "prevention": preventions,
            "soils": soils,
            "climates": climates,
            "provenance": provenance,
            "status": "Found in trusted knowledge sources." if (pathogens or symptoms or treatments) else "Not found in trusted knowledge sources.",
        }
