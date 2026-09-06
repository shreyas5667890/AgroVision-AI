"""
Evidence Validation Engine for AgroVision AI.

Implements deterministic validation rules across relevance, source credibility,
crop consistency, disease consistency, metadata availability, and cross-source
agreement, producing a verified and auditable VerifiedContext object.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from config import (
    EVIDENCE_MIN_RELEVANCE,
    EVIDENCE_REQUIRE_CROP_CONSISTENCY,
    EVIDENCE_REQUIRE_DISEASE_CONSISTENCY,
    EVIDENCE_REQUIRE_PROVENANCE,
)
from retrieval.evidence.conflict_detector import ConflictDetector
from retrieval.evidence.deduplicator import EvidenceDeduplicator
from retrieval.evidence.models import (
    ValidatedEvidenceItem,
    ValidationSummary,
    VerifiedContext,
)
from retrieval.query_builder import CROP_ALIASES, normalize_crop

logger = logging.getLogger("AgroVision.Evidence.Validator")


class EvidenceValidator:
    """
    Deterministic quality-control validator for retrieved agricultural evidence.

    NOTE ON VALIDATION MEANING:
    `verified = True` strictly signifies that an evidence item satisfied all
    deterministic quality, crop/disease consistency, and provenance rules defined
    by this layer, making it suitable for downstream LLM synthesis.
    It does NOT constitute an assertion of absolute scientific truth.
    `verified = False` indicates rule violation (e.g. crop mismatch, missing metadata)
    and is preserved in `rejected_evidence` with explicit reasons.
    """

    def __init__(
        self,
        min_relevance: float = EVIDENCE_MIN_RELEVANCE,
        require_provenance: bool = EVIDENCE_REQUIRE_PROVENANCE,
        require_crop_consistency: bool = EVIDENCE_REQUIRE_CROP_CONSISTENCY,
        require_disease_consistency: bool = EVIDENCE_REQUIRE_DISEASE_CONSISTENCY,
        deduplicator: EvidenceDeduplicator | None = None,
        conflict_detector: ConflictDetector | None = None,
    ) -> None:
        self.min_relevance = min_relevance
        self.require_provenance = require_provenance
        self.require_crop_consistency = require_crop_consistency
        self.require_disease_consistency = require_disease_consistency
        self.deduplicator = deduplicator or EvidenceDeduplicator()
        self.conflict_detector = conflict_detector or ConflictDetector()

    def validate(
        self,
        crag_result: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> VerifiedContext:
        """
        Validate retrieved evidence candidates from Phase 8 CRAG.

        Args:
            crag_result: CRAG response dictionary or CRAGResult instance.
            context: Farm and agricultural query context dictionary.

        Returns:
            VerifiedContext: Complete auditable validation result container.
        """
        start_time = time.time()
        ctx = context or {}

        original_query = crag_result.get("original_query") or ctx.get("user_question") or ""
        effective_query = crag_result.get("effective_query") or original_query
        crag_status = crag_result.get("status", "unknown")
        crag_confidence = float(crag_result.get("confidence_score") or crag_result.get("relevance", {}).get("score") or 0.0)
        errors = dict(crag_result.get("errors") or {})

        # 1. Handle upstream retrieval/pipeline failure
        if not crag_result.get("available", True) and not crag_result.get("final_evidence"):
            return VerifiedContext(
                available=False,
                status="validation_failed",
                query=original_query,
                effective_query=effective_query,
                crag_status=crag_status,
                crag_confidence=crag_confidence,
                verified_evidence=[],
                rejected_evidence=[],
                conflicts=[],
                duplicates=[],
                validation_summary={"total": 0, "verified": 0, "rejected": 0, "conflicted": 0, "duplicates": 0, "agreements": 0},
                provenance={},
                latency_ms=(time.time() - start_time) * 1000,
                errors=errors or {"pipeline": "Upstream retrieval/CRAG failed"},
            )

        raw_candidates = list(crag_result.get("final_evidence") or [])

        # 2. Handle empty candidate pool
        if not raw_candidates:
            return VerifiedContext(
                available=True,
                status="insufficient_evidence",
                query=original_query,
                effective_query=effective_query,
                crag_status=crag_status,
                crag_confidence=crag_confidence,
                verified_evidence=[],
                rejected_evidence=[],
                conflicts=[],
                duplicates=[],
                validation_summary={"total": 0, "verified": 0, "rejected": 0, "conflicted": 0, "duplicates": 0, "agreements": 0},
                provenance={},
                latency_ms=(time.time() - start_time) * 1000,
                errors=errors,
            )

        # 3. Step: Deduplication
        unique_candidates, duplicate_records = self.deduplicator.deduplicate(raw_candidates)

        # 4. Step: Conflict and Cross-Evidence Analysis
        conflict_records = self.conflict_detector.analyze_evidence(unique_candidates, context=ctx)

        # 5. Step: Validate Individual Candidates
        verified_items: list[dict[str, Any]] = []
        rejected_items: list[dict[str, Any]] = []
        agreements_count = 0

        target_crop = normalize_crop(ctx.get("current_crop") or ctx.get("crop"))
        target_disease = str(ctx.get("primary_disease") or ctx.get("disease") or "").lower().strip()
        if target_disease in {"healthy", "none", "unknown"}:
            target_disease = ""

        for cand in unique_candidates:
            val_reasons: list[str] = []
            is_valid = True

            cand_id = cand.get("candidate_id", "unknown_cand")
            content = (cand.get("content") or cand.get("text") or cand.get("fact") or "").strip()
            source_types = cand.get("source_type") or []
            if isinstance(source_types, str):
                source_types = [source_types]
            is_graph = "graph" in source_types or bool(cand.get("subject"))

            # Resolve metadata fields
            meta = dict(cand.get("metadata") or {})
            doc_meta = dict(meta.get("document_metadata") or cand.get("document_metadata") or {})
            provenance = dict(cand.get("provenance") or meta.get("provenance") or {})

            source = cand.get("source") or provenance.get("source") or meta.get("source") or ""
            doc_id = cand.get("document_id") or doc_meta.get("document_id") or provenance.get("document_id")
            page = cand.get("page") or doc_meta.get("page") or provenance.get("page")

            # Scores
            rel_score = float(cand.get("relevance_score") or cand.get("retrieval_score") or 0.0)
            ret_score = float(cand.get("retrieval_score") or 0.0)
            rerank_score = float(cand.get("reranker_score") or 0.0)

            # --- RULE 1: Relevance Check ---
            if rel_score < self.min_relevance:
                is_valid = False
                val_reasons.append("low_relevance")

            # --- RULE 2 & 5: Source Credibility & Metadata Availability ---
            if self.require_provenance:
                if not source or str(source).lower() in {"unknown", "none", ""}:
                    is_valid = False
                    val_reasons.append("untraceable_source")

                if not is_graph:
                    # Document chunk requires valid document_id
                    if not doc_id or str(doc_id).lower() in {"unknown", "none", ""}:
                        is_valid = False
                        val_reasons.append("missing_document_id")
                else:
                    # Graph fact requires valid subject, relationship, object
                    g_subj = cand.get("subject") or meta.get("subject")
                    g_rel = cand.get("relationship") or meta.get("relationship")
                    g_obj = cand.get("object") or meta.get("object")
                    if not (g_subj and g_rel and g_obj):
                        is_valid = False
                        val_reasons.append("incomplete_graph_triple")

            # --- RULE 3: Crop Consistency ---
            if self.require_crop_consistency and target_crop and target_crop != "unknown":
                cand_crop = normalize_crop(
                    meta.get("crop")
                    or doc_meta.get("crop")
                    or cand.get("subject")
                    or meta.get("subject")
                    or cand.get("object")
                    or meta.get("object")
                )

                content_lower = content.lower()
                crop_alias = CROP_ALIASES.get(target_crop, "")

                # Explicit conflicting crop
                if cand_crop and cand_crop not in {"multicrop", "general", target_crop}:
                    is_valid = False
                    val_reasons.append("crop_mismatch")
                elif not cand_crop or cand_crop in {"multicrop", "general"}:
                    # If candidate metadata doesn't specify crop, check content text
                    has_crop_mention = (target_crop in content_lower) or (crop_alias and crop_alias in content_lower)
                    if not has_crop_mention and not is_graph and cand_crop not in {"multicrop", "general"}:
                        is_valid = False
                        val_reasons.append("crop_mismatch")

            # --- RULE 4: Disease Consistency ---
            if self.require_disease_consistency and target_disease:
                cand_disease = str(
                    meta.get("disease")
                    or doc_meta.get("disease")
                    or cand.get("subject")
                    or meta.get("subject")
                    or cand.get("object")
                    or meta.get("object")
                    or ""
                ).lower().strip()

                content_lower = content.lower()
                disease_tokens = [t for t in re.findall(r"\b\w+\b", target_disease) if len(t) > 3]

                matches_disease = (
                    (target_disease in cand_disease)
                    or (target_disease in content_lower)
                    or (any(t in cand_disease or t in content_lower for t in disease_tokens))
                )

                if not matches_disease and cand_disease and cand_disease not in {"general", "none", "", "unknown"}:
                    is_valid = False
                    val_reasons.append("disease_mismatch")

            # Agreement flag tracking
            if cand.get("graph_document_agreement"):
                agreements_count += 1

            # Construct standardized evidence item
            val_item = ValidatedEvidenceItem(
                candidate_id=cand_id,
                chunk_id=cand.get("chunk_id"),
                content=content,
                verified=is_valid,
                relevance_score=rel_score,
                retrieval_score=ret_score,
                reranker_score=rerank_score,
                source_type=source_types,
                source=str(source),
                document_id=str(doc_id) if doc_id else None,
                page=int(page) if page is not None and str(page).isdigit() else None,
                potential_conflict=bool(cand.get("potential_conflict", False)),
                graph_document_agreement=bool(cand.get("graph_document_agreement", False)),
                validation_reasons=val_reasons,
                provenance=provenance,
                metadata=meta,
            )

            if is_valid:
                verified_items.append(val_item.to_dict())
            else:
                rejected_items.append(val_item.to_dict())

        # 6. Step: Determine VerifiedContext status
        if not verified_items:
            final_status = "insufficient_evidence"
        elif conflict_records:
            final_status = "partially_verified"
        elif rejected_items:
            final_status = "partially_verified" if crag_status == "insufficient_evidence" else "verified"
        else:
            final_status = "verified"

        # Edge case: If CRAG explicitly concluded insufficient evidence and no candidates met high confidence
        if crag_status == "insufficient_evidence" and crag_confidence < 0.55:
            final_status = "insufficient_evidence"

        summary = ValidationSummary(
            total_candidates=len(raw_candidates),
            verified_count=len(verified_items),
            rejected_count=len(rejected_items),
            conflict_count=len(conflict_records),
            duplicate_count=len(duplicate_records),
            agreement_count=agreements_count,
        )

        provenance_summary = {
            "sources": sorted(list({v.get("source", "") for v in verified_items if v.get("source")})),
            "source_types": sorted(list({st for v in verified_items for st in v.get("source_type", [])})),
            "documents": sorted(list({v.get("document_id", "") for v in verified_items if v.get("document_id")})),
        }

        latency = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"Evidence Validation finished: status='{final_status}', verified={len(verified_items)}, "
            f"rejected={len(rejected_items)}, conflicts={len(conflict_records)}, duplicates={len(duplicate_records)} ({latency}ms)"
        )

        return VerifiedContext(
            available=True,
            status=final_status,
            query=original_query,
            effective_query=effective_query,
            crag_status=crag_status,
            crag_confidence=crag_confidence,
            verified_evidence=verified_items,
            rejected_evidence=rejected_items,
            conflicts=[c.to_dict() for c in conflict_records],
            duplicates=[d.to_dict() for d in duplicate_records],
            validation_summary=summary.to_dict(),
            provenance=provenance_summary,
            latency_ms=latency,
            errors=errors,
        )
