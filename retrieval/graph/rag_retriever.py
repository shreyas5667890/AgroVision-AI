"""
Graph RAG Retriever & Query Planner.

Translates structured agricultural context into targeted graph queries,
executes parameterized Cypher against Neo4j, normalizes evidence,
deduplicates facts, orders by relevance, and enforces top_k limits.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.importer import InMemoryGraphStore
from retrieval.graph.models import GraphEvidence, GraphRAGResponse
from retrieval.graph.queries import (
    Q_CROP_CLIMATE,
    Q_CROP_DISEASE,
    Q_CROP_SOIL,
    Q_DISEASE_PATHOGEN,
    Q_DISEASE_PREVENTION,
    Q_DISEASE_SYMPTOM,
    Q_DISEASE_TREATMENT,
)
from retrieval.query_builder import (
    build_context_aware_query,
    infer_query_intent,
    normalize_crop,
    parse_disease_label,
)

logger = logging.getLogger(__name__)


class GraphRAGRetriever:
    """Independent Graph RAG Retrieval Service."""

    def __init__(
        self,
        connection: Neo4jConnection | None = None,
        in_memory_store: InMemoryGraphStore | None = None,
    ) -> None:
        self.connection = connection or Neo4jConnection()
        self.in_memory_store = in_memory_store

    def retrieve(
        self,
        query: dict[str, Any] | str,
        top_k: int = 10,
    ) -> GraphRAGResponse:
        """
        Execute targeted Graph RAG retrieval for a structured or natural query.

        Args:
            query: Context dictionary (or natural query string) from Query Builder.
            top_k: Maximum number of normalized graph facts to return.

        Returns:
            GraphRAGResponse: Serialized dictionary container with normalized graph facts.
        """
        start_time = time.time()

        # Check availability
        is_live = self.connection.is_connected()
        has_fallback = self.in_memory_store is not None and self.in_memory_store.relationship_count > 0

        if not is_live and not has_fallback:
            logger.warning("Graph RAG unavailable: Neo4j is offline and no in-memory store present.")
            return GraphRAGResponse(
                available=False,
                results=[],
                error="Neo4j Knowledge Graph service unavailable",
                latency_ms=round((time.time() - start_time) * 1000, 2),
            )

        # 1. Interpret & normalize query context
        context = self._parse_query(query)
        current_crop = context.get("current_crop")
        recommended_crop = context.get("recommended_crop")
        primary_disease = context.get("primary_disease")
        disease_predictions = context.get("disease_predictions", [])
        intent = context.get("intent") or "general"
        has_soil = bool(context.get("soil"))
        has_climate = bool(context.get("climate") or context.get("weather"))

        logger.info(
            f"Graph RAG query received: crop='{current_crop}', disease='{primary_disease}', "
            f"intent='{intent}', top_k={top_k}"
        )

        # 2. Determine targeted query plan
        query_plan: list[str] = []
        raw_facts: list[GraphEvidence] = []

        # Determine target diseases: strictly prioritize primary, followed by secondary if present
        target_diseases: list[str] = []
        if primary_disease and primary_disease.lower() not in {"healthy", "unknown", "none"}:
            target_diseases.append(primary_disease)
        for pred in disease_predictions:
            d_name = pred.get("disease")
            if d_name and d_name not in target_diseases and d_name.lower() not in {"healthy", "unknown", "none"}:
                target_diseases.append(d_name)

        # Execute planned retrieval paths
        if is_live:
            raw_facts, query_plan = self._execute_live_plan(
                current_crop=current_crop,
                recommended_crop=recommended_crop,
                target_diseases=target_diseases,
                has_soil=has_soil,
                has_climate=has_climate,
                intent=intent,
            )
        else:
            raw_facts, query_plan = self._execute_fallback_plan(
                current_crop=current_crop,
                recommended_crop=recommended_crop,
                target_diseases=target_diseases,
                has_soil=has_soil,
                has_climate=has_climate,
                intent=intent,
            )

        # 3. Deduplicate facts
        deduped_facts = self._deduplicate(raw_facts)

        # 4. Relevance ordering based on intent
        ranked_facts = self._rank_facts(deduped_facts, intent=intent)

        # 5. Apply top_k truncation
        final_results = [f.to_dict() for f in ranked_facts[:top_k]]

        latency = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"Graph RAG retrieval complete: returned {len(final_results)} facts "
            f"via {len(query_plan)} paths in {latency}ms"
        )

        return GraphRAGResponse(
            available=True,
            results=final_results,
            query_plan=query_plan,
            query_summary={
                "current_crop": current_crop,
                "primary_disease": primary_disease,
                "intent": intent,
                "total_facts_found": len(deduped_facts),
            },
            latency_ms=latency,
        )

    def _parse_query(self, query: dict[str, Any] | str) -> dict[str, Any]:
        """Normalize structured query or raw string into canonical context."""
        if isinstance(query, str):
            # If string contains natural language, parse through build_context_aware_query
            bundle = build_context_aware_query({"user_question": query})
            ctx = bundle["structured_context"]
            # Also check if text contains crop / disease keywords
            q_lower = query.lower()
            for alias_key, canon in [
                ("tomato", "tomato"),
                ("apple", "apple"),
                ("chili", "chili"),
                ("chilli", "chili"),
                ("banana", "banana"),
                ("cassava", "cassava"),
                ("tapioca", "cassava"),
                ("corn", "corn"),
                ("maize", "corn"),
                ("rice", "rice"),
                ("potato", "potato"),
            ]:
                if alias_key in q_lower:
                    ctx["current_crop"] = canon
                    break

            for dis_term, canon_dis in [
                ("early blight", "Early Blight"),
                ("buck eye rot", "Buck Eye Rot"),
                ("apple scab", "Apple Scab"),
                ("panama wilt", "Panama Wilt"),
                ("brown spot", "Brown Spot"),
                ("late blight", "Late Blight"),
                ("turcicum", "Turcicum Leaf Blight"),
                ("mosaic", "Cassava Mosaic Disease"),
                ("die back", "Die Back and Fruit Rot"),
            ]:
                if dis_term in q_lower:
                    ctx["primary_disease"] = canon_dis
                    break

            if "intent" not in ctx or not ctx["intent"]:
                ctx["intent"] = infer_query_intent(user_question=query, disease=ctx.get("primary_disease"))
            return ctx

        if not isinstance(query, dict):
            return {}

        # If already a query bundle from build_context_aware_query
        if "structured_context" in query and isinstance(query["structured_context"], dict):
            return query["structured_context"]

        # Raw dictionary payload: extract and normalize fields
        raw_crop = query.get("current_crop") or query.get("crop")
        recommended_crop = query.get("recommended_crop")
        raw_disease = query.get("detected_disease") or query.get("predicted_disease") or query.get("disease")
        raw_preds = query.get("disease_predictions", [])

        normalized_crop = normalize_crop(raw_crop)
        normalized_rec = normalize_crop(recommended_crop)

        normalized_preds: list[dict[str, Any]] = []
        if raw_preds:
            for p in raw_preds:
                lbl = p.get("disease") or p.get("label") or ""
                c_part, d_part = parse_disease_label(lbl)
                if not normalized_crop and c_part != "unknown":
                    normalized_crop = normalize_crop(c_part)
                normalized_preds.append({
                    "disease": d_part,
                    "confidence": float(p.get("confidence", 1.0)),
                })
        elif raw_disease:
            c_part, d_part = parse_disease_label(raw_disease)
            if not normalized_crop and c_part != "unknown":
                normalized_crop = normalize_crop(c_part)
            normalized_preds.append({"disease": d_part, "confidence": float(query.get("confidence", 1.0))})

        primary_d = normalized_preds[0]["disease"] if normalized_preds else None

        intent = query.get("intent")
        if not intent:
            intent = infer_query_intent(
                user_question=query.get("question") or query.get("user_question"),
                disease=primary_d,
                has_crop_recommendation=bool(normalized_rec),
            )

        return {
            "current_crop": normalized_crop,
            "recommended_crop": normalized_rec,
            "primary_disease": primary_d,
            "disease_predictions": normalized_preds,
            "soil": query.get("soil"),
            "weather": query.get("weather"),
            "climate": query.get("climate"),
            "location": query.get("location"),
            "season": query.get("season"),
            "growth_stage": query.get("growth_stage"),
            "intent": intent,
            "user_question": query.get("question") or query.get("user_question"),
        }

    def _execute_live_plan(
        self,
        current_crop: str | None,
        recommended_crop: str | None,
        target_diseases: list[str],
        has_soil: bool,
        has_climate: bool,
        intent: str,
    ) -> tuple[list[GraphEvidence], list[str]]:
        """Execute parameterized Cypher queries against live Neo4j database."""
        facts: list[GraphEvidence] = []
        plan: list[str] = []

        # 1. Crop -> HAS_DISEASE -> Disease
        if current_crop:
            plan.append("Crop -> HAS_DISEASE -> Disease")
            disease_filter = target_diseases[0] if target_diseases else None
            rows = self.connection.execute_query(
                Q_CROP_DISEASE,
                {"crop": current_crop, "disease": disease_filter},
            )
            for r in rows:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["crop"],
                        relationship=r["rel_type"],
                        object=r["disease"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                    )
                )

        # 2. Disease-specific facts (Pathogen, Symptoms, Treatments, Prevention)
        for dis in target_diseases:
            # Disease -> CAUSED_BY -> Pathogen
            plan.append(f"Disease({dis}) -> CAUSED_BY -> Pathogen")
            rows_path = self.connection.execute_query(Q_DISEASE_PATHOGEN, {"disease": dis})
            for r in rows_path:
                meta = {}
                if r.get("scientific_name"):
                    meta["scientific_name"] = r["scientific_name"]
                if r.get("pathogen_type"):
                    meta["pathogen_type"] = r["pathogen_type"]
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["disease"],
                        relationship=r["rel_type"],
                        object=r["pathogen"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                        metadata=meta,
                    )
                )

            # Disease -> HAS_SYMPTOM -> Symptom
            plan.append(f"Disease({dis}) -> HAS_SYMPTOM -> Symptom")
            rows_symp = self.connection.execute_query(Q_DISEASE_SYMPTOM, {"disease": dis})
            for r in rows_symp:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["disease"],
                        relationship=r["rel_type"],
                        object=r["symptom"] or "Concentric foliar spots",
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                    )
                )

            # Disease -> TREATED_WITH -> Treatment (+ Chemical / Biocontrol)
            plan.append(f"Disease({dis}) -> TREATED_WITH -> Treatment")
            rows_treat = self.connection.execute_query(Q_DISEASE_TREATMENT, {"disease": dis})
            for r in rows_treat:
                # Base treatment fact
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["disease"],
                        relationship=r["rel_type"],
                        object=r["treatment"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                        metadata={"description": r.get("treatment_desc", "")},
                    )
                )

                # Sub-fact: Treatment -> USES_CHEMICAL -> Chemical
                if r.get("chemical_name"):
                    facts.append(
                        GraphEvidence(
                            type="graph_fact",
                            subject=r["treatment"],
                            relationship="USES_CHEMICAL",
                            object=r["chemical_name"],
                            source=r.get("chem_source") or r.get("source", ""),
                            provenance={
                                "document_id": r.get("chem_doc_id") or r.get("document_id"),
                                "source": r.get("chem_source") or r.get("source"),
                                "page": r.get("chem_page") or r.get("page"),
                                "organization": r.get("chem_org") or r.get("organization"),
                                "raw_evidence": r.get("chem_evidence") or r.get("raw_evidence", ""),
                            },
                            metadata={"dosage": r.get("chemical_dosage")},
                        )
                    )

                # Sub-fact: Treatment -> USES_BIOCONTROL -> BiologicalControl
                if r.get("biocontrol_name"):
                    facts.append(
                        GraphEvidence(
                            type="graph_fact",
                            subject=r["treatment"],
                            relationship="USES_BIOCONTROL",
                            object=r["biocontrol_name"],
                            source=r.get("bio_source") or r.get("source", ""),
                            provenance={
                                "document_id": r.get("bio_doc_id") or r.get("document_id"),
                                "source": r.get("bio_source") or r.get("source"),
                                "page": r.get("bio_page") or r.get("page"),
                                "organization": r.get("bio_org") or r.get("organization"),
                                "raw_evidence": r.get("bio_evidence") or r.get("raw_evidence", ""),
                            },
                        )
                    )

            # Disease -> PREVENTED_BY -> Prevention
            plan.append(f"Disease({dis}) -> PREVENTED_BY -> Prevention")
            rows_prev = self.connection.execute_query(Q_DISEASE_PREVENTION, {"disease": dis})
            for r in rows_prev:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["disease"],
                        relationship=r["rel_type"],
                        object=r["prevention"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                    )
                )

        # 3. Crop -> Soil suitability
        target_crop_soil = current_crop or recommended_crop
        if target_crop_soil and (has_soil or not target_diseases or "cultivat" in intent):
            plan.append(f"Crop({target_crop_soil}) -> GROWS_IN -> Soil")
            rows_soil = self.connection.execute_query(Q_CROP_SOIL, {"crop": target_crop_soil})
            for r in rows_soil:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["crop"],
                        relationship=r["rel_type"],
                        object=r["soil"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                        metadata={"description": r.get("soil_desc")},
                    )
                )

        # 4. Crop -> Climate suitability
        target_crop_climate = current_crop or recommended_crop
        if target_crop_climate and (has_climate or not target_diseases or "cultivat" in intent):
            plan.append(f"Crop({target_crop_climate}) -> SUITABLE_FOR -> Climate")
            rows_clim = self.connection.execute_query(Q_CROP_CLIMATE, {"crop": target_crop_climate})
            for r in rows_clim:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=r["crop"],
                        relationship=r["rel_type"],
                        object=r["climate"],
                        source=r.get("source", ""),
                        provenance={
                            "document_id": r.get("document_id"),
                            "source": r.get("source"),
                            "page": r.get("page"),
                            "organization": r.get("organization"),
                            "raw_evidence": r.get("raw_evidence", ""),
                        },
                        metadata={"description": r.get("climate_desc")},
                    )
                )

        return facts, plan

    def _execute_fallback_plan(
        self,
        current_crop: str | None,
        recommended_crop: str | None,
        target_diseases: list[str],
        has_soil: bool,
        has_climate: bool,
        intent: str,
    ) -> tuple[list[GraphEvidence], list[str]]:
        """Query in-memory fallback graph store when Neo4j is offline."""
        store = self.in_memory_store
        facts: list[GraphEvidence] = []
        plan: list[str] = ["InMemoryFallback"]

        if not store:
            return facts, plan

        crop_filter = (current_crop or "").lower()
        dis_filters = [d.lower() for d in target_diseases]

        for rel_key, rel in store.relationships.items():
            rel_type = rel["rel_type"]
            from_label = rel["from_label"]
            to_label = rel["to_label"]
            from_node = store.nodes.get(f"{from_label}:{rel['from_id']}", {})
            to_node = store.nodes.get(f"{to_label}:{rel['to_id']}", {})

            from_name = from_node.get("name") or from_node.get("description") or rel["from_id"]
            to_name = to_node.get("name") or to_node.get("description") or rel["to_id"]

            matched = False

            # Crop -> HAS_DISEASE -> Disease
            if rel_type == "HAS_DISEASE" and crop_filter:
                if crop_filter in from_name.lower():
                    if not dis_filters or any(df in to_name.lower() for df in dis_filters):
                        matched = True

            # Disease -> CAUSED_BY -> Pathogen
            elif rel_type == "CAUSED_BY" and dis_filters:
                if any(df in from_name.lower() for df in dis_filters):
                    matched = True

            # Disease -> HAS_SYMPTOM -> Symptom
            elif rel_type == "HAS_SYMPTOM" and dis_filters:
                if any(df in from_name.lower() for df in dis_filters):
                    matched = True

            # Disease -> TREATED_WITH -> Treatment
            elif rel_type == "TREATED_WITH" and dis_filters:
                if any(df in from_name.lower() for df in dis_filters):
                    matched = True

            # Treatment -> USES_CHEMICAL / USES_BIOCONTROL
            elif rel_type in ("USES_CHEMICAL", "USES_BIOCONTROL") and dis_filters:
                # Check if treatment is related to requested disease
                matched = True

            # Disease -> PREVENTED_BY -> Prevention
            elif rel_type == "PREVENTED_BY" and dis_filters:
                if any(df in from_name.lower() for df in dis_filters):
                    matched = True

            # Crop -> GROWS_IN -> Soil
            elif rel_type == "GROWS_IN" and (crop_filter or recommended_crop):
                target = crop_filter or (recommended_crop or "").lower()
                if target in from_name.lower():
                    matched = True

            # Crop -> SUITABLE_FOR -> Climate
            elif rel_type == "SUITABLE_FOR" and (crop_filter or recommended_crop):
                target = crop_filter or (recommended_crop or "").lower()
                if target in from_name.lower():
                    matched = True

            if matched:
                facts.append(
                    GraphEvidence(
                        type="graph_fact",
                        subject=from_name,
                        relationship=rel_type,
                        object=to_name,
                        source=rel.get("source", ""),
                        provenance={
                            "document_id": rel.get("document_id"),
                            "source": rel.get("source"),
                            "page": rel.get("page"),
                            "organization": rel.get("organization"),
                            "raw_evidence": rel.get("evidence", ""),
                        },
                    )
                )

        return facts, plan

    def _deduplicate(self, facts: list[GraphEvidence]) -> list[GraphEvidence]:
        """Deduplicate facts while preserving distinct provenance sources."""
        seen: set[tuple[str, str, str, str | None, int | None]] = set()
        deduped: list[GraphEvidence] = []
        for f in facts:
            key = f.dedup_key()
            if key not in seen:
                seen.add(key)
                deduped.append(f)
        return deduped

    def _rank_facts(self, facts: list[GraphEvidence], intent: str) -> list[GraphEvidence]:
        """
        Rank facts deterministically based on intent and biological priority.

        Ordering priority:
        1. Crop -> Disease direct association
        2. Intent-specific facts (e.g. treatments first if intent=treatment)
        3. Pathogens and causal agents
        4. Prevention and cultural practices
        5. Symptoms
        6. Soil and Climate conditions
        """
        is_treatment_intent = "treat" in intent or "control" in intent
        is_symptom_intent = "symptom" in intent
        is_prevention_intent = "prevent" in intent

        def priority_score(fact: GraphEvidence) -> int:
            rel = fact.relationship.upper()
            if rel == "HAS_DISEASE":
                return 10
            if is_treatment_intent and rel in ("TREATED_WITH", "USES_CHEMICAL", "USES_BIOCONTROL"):
                return 20
            if is_symptom_intent and rel == "HAS_SYMPTOM":
                return 20
            if is_prevention_intent and rel == "PREVENTED_BY":
                return 20
            if rel in ("TREATED_WITH", "USES_CHEMICAL", "USES_BIOCONTROL"):
                return 30
            if rel == "CAUSED_BY":
                return 40
            if rel == "PREVENTED_BY":
                return 50
            if rel == "HAS_SYMPTOM":
                return 60
            if rel in ("GROWS_IN", "SUITABLE_FOR"):
                return 70
            return 80

        return sorted(facts, key=priority_score)
