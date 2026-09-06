"""
Evidence Deduplication Engine for AgroVision AI.

Identifies exact and semantic duplicates among document chunks and graph facts,
tracks multi-source corroboration (e.g. ChromaDB + BM25), and prevents duplicate
retrieval hits from being double-counted as independent evidence.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from retrieval.evidence.models import DuplicateRecord

logger = logging.getLogger("AgroVision.Evidence.Deduplicator")


class EvidenceDeduplicator:
    """
    Deduplicates evidence candidates across vector, lexical, and graph sources.
    """

    @staticmethod
    def _normalize_text_key(text: str) -> str:
        """Create a compact hashable fingerprint of content text."""
        clean = re.sub(r"\s+", " ", text).strip().lower()
        return clean[:160]

    def deduplicate(
        self, candidates: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[DuplicateRecord]]:
        """
        Deduplicate candidates while preserving source coverage and ranking.

        Args:
            candidates: List of reranked/CRAG candidate dictionaries.

        Returns:
            tuple of (unique_candidates, duplicate_records)
        """
        unique_candidates: list[dict[str, Any]] = []
        duplicate_records: list[DuplicateRecord] = []

        seen_chunk_ids: dict[str, dict[str, Any]] = {}
        seen_doc_pages: dict[tuple[str, Any, str], dict[str, Any]] = {}
        seen_graph_facts: dict[tuple[str, str, str], dict[str, Any]] = {}

        for cand in candidates:
            cand_id = cand.get("candidate_id", "")
            chunk_id = cand.get("chunk_id") or cand.get("metadata", {}).get("chunk_id")
            content = (cand.get("content") or cand.get("text") or cand.get("fact") or "").strip()
            text_fp = self._normalize_text_key(content)

            meta = cand.get("metadata") or {}
            doc_meta = meta.get("document_metadata") or cand.get("document_metadata") or {}
            doc_id = cand.get("document_id") or doc_meta.get("document_id") or cand.get("provenance", {}).get("document_id")
            page = cand.get("page") or doc_meta.get("page") or cand.get("provenance", {}).get("page")

            # Check graph triple identity
            subject = str(cand.get("subject") or meta.get("subject") or "").lower().strip()
            relationship = str(cand.get("relationship") or meta.get("relationship") or "").lower().strip()
            obj = str(cand.get("object") or meta.get("object") or "").lower().strip()
            is_graph = any(st == "graph" for st in (cand.get("source_type") or [])) or (subject and relationship and obj)

            is_duplicate = False
            dup_type = ""
            original_cand: dict[str, Any] | None = None
            dup_reason = ""

            # 1. Check exact chunk_id match
            if chunk_id and chunk_id in seen_chunk_ids:
                is_duplicate = True
                dup_type = "chunk_id_match"
                original_cand = seen_chunk_ids[chunk_id]
                dup_reason = f"Candidate shares identical chunk_id='{chunk_id}' with '{original_cand.get('candidate_id')}'"

            # 2. Check document + page + content fingerprint match
            elif doc_id and page is not None and (doc_id, page, text_fp) in seen_doc_pages:
                is_duplicate = True
                dup_type = "document_page_content_match"
                original_cand = seen_doc_pages[(doc_id, page, text_fp)]
                dup_reason = f"Candidate shares identical document='{doc_id}', page={page}, and content fingerprint"

            # 3. Check graph fact triple match
            elif is_graph and subject and relationship and obj and (subject, relationship, obj) in seen_graph_facts:
                is_duplicate = True
                dup_type = "graph_fact_match"
                original_cand = seen_graph_facts[(subject, relationship, obj)]
                dup_reason = f"Candidate shares identical graph fact ({subject})-[{relationship}]->({obj})"

            # 4. Content fingerprint match for documents
            elif text_fp and len(text_fp) > 40:
                for existing in unique_candidates:
                    existing_content = (existing.get("content") or existing.get("text") or existing.get("fact") or "").strip()
                    if self._normalize_text_key(existing_content) == text_fp:
                        is_duplicate = True
                        dup_type = "identical_content"
                        original_cand = existing
                        dup_reason = f"Candidate has identical text content to '{existing.get('candidate_id')}'"
                        break

            if is_duplicate and original_cand is not None:
                # Merge source types onto original candidate (e.g. vector + bm25)
                orig_sources = original_cand.get("source_type") or []
                if isinstance(orig_sources, str):
                    orig_sources = [orig_sources]
                new_sources = cand.get("source_type") or []
                if isinstance(new_sources, str):
                    new_sources = [new_sources]

                merged_sources = sorted(list(set(orig_sources + new_sources)))
                original_cand["source_type"] = merged_sources
                original_cand["source_count"] = len(merged_sources)

                # Track duplicate record
                dup_rec = DuplicateRecord(
                    duplicate_id=cand_id,
                    original_id=original_cand.get("candidate_id", ""),
                    duplicate_type=dup_type,
                    source_types=new_sources,
                    reason=dup_reason,
                )
                duplicate_records.append(dup_rec)
                logger.debug(f"Detected duplicate candidate '{cand_id}': {dup_reason}")
            else:
                unique_candidates.append(cand)
                if chunk_id:
                    seen_chunk_ids[chunk_id] = cand
                if doc_id and page is not None and text_fp:
                    seen_doc_pages[(doc_id, page, text_fp)] = cand
                if is_graph and subject and relationship and obj:
                    seen_graph_facts[(subject, relationship, obj)] = cand

        return unique_candidates, duplicate_records
