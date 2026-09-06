"""
Contradiction and Agreement Detection Engine for AgroVision AI.

Analyzes cross-evidence consistency between Knowledge Graph facts and document chunks,
detects semantic agreements, and flags potential contradictions without deleting
conflicting evidence.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from retrieval.evidence.models import ConflictRecord

logger = logging.getLogger("AgroVision.Evidence.ConflictDetector")

# Common chemical treatments to check for affirmative vs prohibitive recommendations
KNOWN_CHEMICALS = [
    "mancozeb",
    "chlorothalonil",
    "copper oxychloride",
    "carbendazim",
    "metalaxyl",
    "ridomil",
    "captan",
    "thiram",
    "streptocycline",
    "imidacloprid",
    "malathion",
    "neem oil",
]

PROHIBITIVE_PATTERNS = [
    r"\bdo not\s+(?:use|apply|spray)\s+{chem}\b",
    r"\bnever\s+(?:use|apply|spray)\s+{chem}\b",
    r"\bavoid\s+(?:using|applying|spraying)?\s+{chem}\b",
    r"\b{chem}\s+should not be\s+(?:used|applied|sprayed)\b",
    r"\b{chem}\s+is not recommended\b",
    r"\b{chem}\s+causes\s+(?:phytotoxicity|damage|injury)\b",
    r"\b{chem}\s+is ineffective\b",
]

AFFIRMATIVE_PATTERNS = [
    r"\b(?:spray|apply|use|recommend(?:ed)?)\s+{chem}\b",
    r"\b{chem}\s+(?:at|@|\d+)\s*(?:g|kg|ml|lit)",
    r"\b{chem}\s+is effective\b",
    r"\b{chem}\s+controls\b",
]


class ConflictDetector:
    """
    Detects contradictions and agreements between document chunks and graph facts.
    """

    def analyze_evidence(
        self,
        candidates: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
    ) -> list[ConflictRecord]:
        """
        Analyze a candidate set for cross-evidence agreements and contradictions.

        Args:
            candidates: List of candidate dictionaries.
            context: Agricultural context (crop, disease, user inquiry).

        Returns:
            list[ConflictRecord]: Identified conflicts (empty if consistent).
        """
        conflicts: list[ConflictRecord] = []
        ctx = context or {}
        target_crop = str(ctx.get("current_crop") or ctx.get("crop") or "").lower().strip()
        target_disease = str(ctx.get("primary_disease") or ctx.get("disease") or "").lower().strip()

        # Separate graph facts and document chunks
        graph_cands: list[dict[str, Any]] = []
        doc_cands: list[dict[str, Any]] = []

        for c in candidates:
            s_types = c.get("source_type") or []
            if isinstance(s_types, str):
                s_types = [s_types]
            if "graph" in s_types or c.get("subject") or c.get("relationship"):
                graph_cands.append(c)
            else:
                doc_cands.append(c)

        # 1. Graph / Document Agreement and Disagreement
        self._check_graph_document_consistency(graph_cands, doc_cands, target_crop, target_disease, conflicts)

        # 2. Contradictory Treatment Recommendations
        self._check_treatment_contradictions(candidates, target_crop, target_disease, conflicts)

        # 3. Contradictory Pathogen Claims
        self._check_pathogen_contradictions(candidates, target_crop, target_disease, conflicts)

        return conflicts

    def _check_graph_document_consistency(
        self,
        graph_cands: list[dict[str, Any]],
        doc_cands: list[dict[str, Any]],
        target_crop: str,
        target_disease: str,
        conflicts: list[ConflictRecord],
    ) -> None:
        """Evaluate alignment between Knowledge Graph facts and document chunks."""
        for g in graph_cands:
            g_subj = str(g.get("subject") or g.get("metadata", {}).get("subject") or "").lower().strip()
            g_rel = str(g.get("relationship") or g.get("metadata", {}).get("relationship") or "").upper().strip()
            g_obj = str(g.get("object") or g.get("metadata", {}).get("object") or "").lower().strip()
            g_id = g.get("candidate_id", "graph_cand")

            if not (g_subj and g_obj):
                continue

            for d in doc_cands:
                d_id = d.get("candidate_id", "doc_cand")
                d_text = (d.get("content") or d.get("text") or "").lower()

                # Check Agreement: Document corroborates graph relationship
                if g_subj in d_text and g_obj in d_text:
                    if g_rel in {"HAS_DISEASE", "AFFECTED_BY", "CAUSED_BY", "TREATED_BY", "MANAGED_BY"}:
                        g["graph_document_agreement"] = True
                        d["graph_document_agreement"] = True
                        logger.debug(f"Detected graph-document agreement between '{g_id}' and '{d_id}' on ({g_subj})-[:{g_rel}]->({g_obj})")

                # Check Disagreement: Same crop and disease query, but graph and document describe conflicting diseases
                d_meta = d.get("metadata") or {}
                doc_disease = str(d_meta.get("disease") or "").lower().strip()

                if g_rel in {"HAS_DISEASE"} and target_crop and (g_subj == target_crop or target_crop in g_subj):
                    # If target disease is specified, and document claims an explicitly different disease for the same crop
                    if target_disease and doc_disease and doc_disease not in {"healthy", "none", "unknown"}:
                        if (g_obj == target_disease or target_disease in g_obj) and doc_disease != g_obj and doc_disease not in g_obj and g_obj not in doc_disease:
                            # Potential disease conflict on same crop inquiry
                            g["potential_conflict"] = True
                            d["potential_conflict"] = True
                            conflict = ConflictRecord(
                                conflict_type="graph_document_disagreement",
                                evidence_ids=[g_id, d_id],
                                reason=(
                                    f"Graph fact asserts crop '{g_subj}' has disease '{g_obj}', "
                                    f"while document evidence asserts crop '{g_subj}' is affected by disease '{doc_disease}'."
                                ),
                                details={"graph_disease": g_obj, "document_disease": doc_disease, "crop": g_subj},
                            )
                            conflicts.append(conflict)
                            logger.info(f"Flagged graph-document conflict: {conflict.reason}")

    def _check_treatment_contradictions(
        self,
        candidates: list[dict[str, Any]],
        target_crop: str,
        target_disease: str,
        conflicts: list[ConflictRecord],
    ) -> None:
        """Detect opposing chemical treatment statements (e.g. recommend vs avoid)."""
        # Collect statements about specific chemicals
        chem_affirmative: dict[str, list[dict[str, Any]]] = {}
        chem_prohibitive: dict[str, list[dict[str, Any]]] = {}

        for cand in candidates:
            text = (cand.get("content") or cand.get("text") or cand.get("fact") or "").lower()
            cand_id = cand.get("candidate_id", "")

            for chem in KNOWN_CHEMICALS:
                if chem not in text:
                    continue

                # Check prohibitive
                is_prohibitive = any(re.search(p.format(chem=re.escape(chem)), text) for p in PROHIBITIVE_PATTERNS)
                # Check affirmative
                is_affirmative = any(re.search(p.format(chem=re.escape(chem)), text) for p in AFFIRMATIVE_PATTERNS)

                if is_prohibitive:
                    chem_prohibitive.setdefault(chem, []).append(cand)
                elif is_affirmative:
                    chem_affirmative.setdefault(chem, []).append(cand)

        # Flag opposing recommendations on the same chemical
        for chem in KNOWN_CHEMICALS:
            if chem in chem_affirmative and chem in chem_prohibitive:
                aff_cands = chem_affirmative[chem]
                pro_cands = chem_prohibitive[chem]
                all_ids = [c.get("candidate_id", "") for c in aff_cands + pro_cands]

                for c in aff_cands + pro_cands:
                    c["potential_conflict"] = True

                conflict = ConflictRecord(
                    conflict_type="contradictory_treatment",
                    evidence_ids=all_ids,
                    reason=(
                        f"Contradictory treatment recommendation for chemical '{chem.title()}': "
                        f"one source recommends application while another source advises against or prohibits it."
                    ),
                    details={"chemical": chem},
                )
                conflicts.append(conflict)
                logger.info(f"Flagged treatment contradiction for '{chem}': {all_ids}")

    def _check_pathogen_contradictions(
        self,
        candidates: list[dict[str, Any]],
        target_crop: str,
        target_disease: str,
        conflicts: list[ConflictRecord],
    ) -> None:
        """Detect conflicting pathogen assertions for the same disease."""
        pathogens_by_disease: dict[str, list[tuple[str, str]]] = {}  # disease -> [(pathogen, candidate_id)]

        for cand in candidates:
            cand_id = cand.get("candidate_id", "")
            meta = cand.get("metadata") or {}
            subj = str(cand.get("subject") or meta.get("subject") or "").lower().strip()
            rel = str(cand.get("relationship") or meta.get("relationship") or "").upper().strip()
            obj = str(cand.get("object") or meta.get("object") or "").lower().strip()

            if rel in {"CAUSED_BY", "PATHOGEN_OF"}:
                disease = subj if rel == "CAUSED_BY" else obj
                pathogen = obj if rel == "CAUSED_BY" else subj
                if disease and pathogen:
                    pathogens_by_disease.setdefault(disease, []).append((pathogen, cand_id))

        for disease, p_list in pathogens_by_disease.items():
            unique_pathogens = {p[0] for p in p_list}
            if len(unique_pathogens) > 1:
                # Conflicting causal organisms asserted for identical disease
                all_ids = [p[1] for p in p_list]
                for cand in candidates:
                    if cand.get("candidate_id") in all_ids:
                        cand["potential_conflict"] = True

                conflict = ConflictRecord(
                    conflict_type="contradictory_pathogen",
                    evidence_ids=all_ids,
                    reason=f"Conflicting pathogens reported for disease '{disease.title()}': {', '.join(sorted(unique_pathogens))}",
                    details={"disease": disease, "pathogens": list(unique_pathogens)},
                )
                conflicts.append(conflict)
                logger.info(f"Flagged pathogen contradiction for '{disease}': {conflict.reason}")
