"""
Master Knowledge-Base Ingestion Pipeline Orchestrator for AgroVision AI.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingestion.bm25_sync import BM25Synchronizer
from ingestion.chroma_sync import ChromaSynchronizer
from ingestion.chunker import DocumentChunk, chunk_extracted_document
from ingestion.graph_extractor import DynamicGraphExtractor
from ingestion.graph_validator import GraphValidator
from ingestion.neo4j_sync import Neo4jSynchronizer
from ingestion.pdf_extractor import PDFExtractor
from ingestion.report import DocumentProcessResult, IngestionReport
from ingestion.scanner import ScannedDocument, scan_knowledge_base
from ingestion.state_manager import DocumentChangeSet, IngestionStateManager
from llm.rag_service import get_rag_service
from retrieval.bm25_service import get_bm25_service
from retrieval.graph_rag_service import get_graph_rag_service

logger = logging.getLogger("AgroVision.Ingestion.Pipeline")

DEFAULT_KB_DIR = Path("data/knowledge_base")
DEFAULT_VECTOR_DB = Path("vector_db")


class KnowledgeBaseIngestionPipeline:
    """
    Production-ready, fully automatic, incremental knowledge-base ingestion pipeline.
    Coordinates scanning, extraction, chunking, embedding, ChromaDB, BM25,
    dynamic graph extraction, validation, and Neo4j synchronization.
    """

    def __init__(
        self,
        kb_dir: Path | str = DEFAULT_KB_DIR,
        vector_db_path: Path | str = DEFAULT_VECTOR_DB,
        manifest_path: Path | str | None = None,
        llm_provider=None,
        enable_ocr: bool = True,
    ) -> None:
        self.kb_dir = Path(kb_dir).resolve()
        self.vector_db_path = Path(vector_db_path).resolve()
        m_path = manifest_path or (self.vector_db_path / "ingestion_manifest.json")

        self.state_manager = IngestionStateManager(manifest_path=m_path)
        self.pdf_extractor = PDFExtractor(enable_ocr=enable_ocr)
        self.chroma_sync = ChromaSynchronizer(vector_db_path=self.vector_db_path)
        self.bm25_sync = BM25Synchronizer()
        self.graph_extractor = DynamicGraphExtractor(llm_provider=llm_provider)
        self.graph_validator = GraphValidator()
        self.neo4j_sync = Neo4jSynchronizer()

    # =========================================================================
    # EXPLICIT PIPELINE STAGE METHODS
    # =========================================================================

    def discover_documents(self, target_document: Path | str | None = None) -> tuple[list[ScannedDocument], list[ScannedDocument]]:
        """Stage 1: Recursively discover PDFs in knowledge base."""
        return scan_knowledge_base(self.kb_dir, target_path=target_document)

    def validate_documents(self, docs: list[ScannedDocument]) -> list[ScannedDocument]:
        """Stage 2: Filter and validate accessible PDF document objects."""
        valid_docs: list[ScannedDocument] = []
        for d in docs:
            if d.path.exists() and d.path.suffix.lower() == ".pdf":
                valid_docs.append(d)
            else:
                logger.warning("Invalid or non-existent PDF skipped: %s", d.path)
        return valid_docs

    def detect_changes(
        self,
        unique_docs: list[ScannedDocument],
        duplicate_docs: list[ScannedDocument],
        force: bool = False,
    ) -> DocumentChangeSet:
        """Stage 3: Compute state delta against persistent manifest."""
        return self.state_manager.compute_changes(unique_docs, duplicate_docs, force=force)

    def extract_documents(self, doc: ScannedDocument):
        """Stage 4: Extract text page by page with OCR fallback."""
        return self.pdf_extractor.extract_document(
            pdf_path=doc.path,
            relative_path=doc.relative_path,
            document_id=doc.document_id,
            document_hash=doc.sha256_hash,
        )

    def extract_metadata(self, pdf_path: Path, relative_path: str, first_pages_text: str = "") -> dict[str, Any]:
        """Stage 5: Infer document title, crop, topic, year, and organization."""
        from ingestion.pdf_extractor import infer_document_metadata
        return infer_document_metadata(pdf_path, relative_path, first_pages_text)

    def chunk_documents(self, extracted_doc) -> list[DocumentChunk]:
        """Stage 6: Split pages into sliding-window text chunks with full provenance."""
        return chunk_extracted_document(extracted_doc)

    def update_chromadb(self, chunks: list[DocumentChunk]) -> dict[str, Any]:
        """Stage 7: Incrementally embed and insert new chunks into ChromaDB."""
        return self.chroma_sync.sync_chunks(chunks)

    def update_bm25(self, force: bool = True) -> dict[str, Any]:
        """Stage 8: Rebuild and synchronize BM25 lexical index."""
        return self.bm25_sync.sync(force=force)

    def extract_graph_knowledge(self, chunks: list[DocumentChunk]):
        """Stage 9: Dynamic agricultural entity and relationship extraction."""
        return self.graph_extractor.extract_from_chunks(chunks)

    def validate_graph_knowledge(self, graph_res):
        """Stage 10: Strict graph schema, non-empty, and confidence validation."""
        return self.graph_validator.validate(graph_res)

    def update_neo4j(self, entities: list[Any], relationships: list[Any]) -> dict[str, Any]:
        """Stage 11: Idempotent merge of validated graph facts into Neo4j and fallback store."""
        return self.neo4j_sync.sync_knowledge(entities=entities, relationships=relationships)

    def validate_ingestion(self) -> dict[str, Any]:
        """Stage 12: Validate database statistics after ingestion."""
        chroma_cnt = self.chroma_sync.get_collection_count()
        stats = self.neo4j_sync.get_stats()
        return {
            "chroma_count": chroma_cnt,
            "neo4j_nodes": stats.get("node_count", 0),
            "neo4j_relationships": stats.get("relationship_count", 0),
            "neo4j_is_live": stats.get("is_live", False),
        }

    def generate_report(self, report: IngestionReport, start_time: float) -> IngestionReport:
        """Stage 13: Compile final telemetry report."""
        report.duration_seconds = round(time.perf_counter() - start_time, 2)
        report.end_time = datetime.now(timezone.utc).isoformat()
        return report

    # =========================================================================
    # PIPELINE EXECUTION ENTRYPOINT
    # =========================================================================

    def run(
        self,
        target_document: Path | str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> IngestionReport:
        """
        Execute complete incremental ingestion pipeline.

        SAFE MODIFIED-DOCUMENT LIFECYCLE:
            old version exists
            → process new version (extract→chunk→graph→validate)
            → new version validated OK
            → remove old document-specific data
            → commit new data & update manifest

        If processing fails, the old working version is preserved.

        Args:
            target_document: Optional specific PDF path to ingest.
            dry_run: If True, analyze changes without modifying any database.
            force: If True, force re-indexing of all existing documents.

        Returns:
            IngestionReport: Detailed telemetry and execution status.
        """
        start_time = time.perf_counter()
        report = IngestionReport(dry_run=dry_run)

        logger.info("=========================================")
        logger.info("Starting AgroVision Knowledge-Base Ingestion")
        logger.info("Knowledge Base Dir: %s", self.kb_dir)
        logger.info("Vector DB Dir:     %s", self.vector_db_path)
        logger.info("Dry Run Mode:      %s", dry_run)
        logger.info("=========================================")

        # Stage 1: Document Discovery & Hashing
        unique_docs, duplicate_docs = self.discover_documents(target_document=target_document)
        unique_docs = self.validate_documents(unique_docs)

        report.discovered_count = len(unique_docs) + len(duplicate_docs)
        report.duplicate_count = len(duplicate_docs)

        # Stage 2: Change Detection
        changes = self.detect_changes(unique_docs, duplicate_docs, force=force)
        report.new_count = len(changes.new_docs)
        report.modified_count = len(changes.modified_docs)
        report.unchanged_count = len(changes.unchanged_docs)
        report.deleted_count = len(changes.deleted_docs)

        # Build old-doc-id lookup for modified documents (old doc_id from manifest)
        # Modified docs have NEW sha256→NEW doc_id; we need old doc_id from manifest to purge old chunks
        existing_manifest = self.state_manager.manifest_data.get("documents", {})
        modified_old_ids: dict[str, str] = {}  # rel_path -> old document_id
        for mod_doc in changes.modified_docs:
            old_entry = existing_manifest.get(mod_doc.relative_path)
            if old_entry and old_entry.get("document_id"):
                modified_old_ids[mod_doc.relative_path] = old_entry["document_id"]

        # Handle Dry-Run Exit
        if dry_run:
            logger.info("Dry run complete. No modifications applied.")
            stats = self.validate_ingestion()
            report.chroma_total_count = stats["chroma_count"]
            report.neo4j_total_nodes = stats["neo4j_nodes"]
            report.neo4j_total_relationships = stats["neo4j_relationships"]
            report.neo4j_is_live = stats["neo4j_is_live"]
            return self.generate_report(report, start_time)

        # Stage 3: Process Deleted Documents (purge old data first - irreversible deletion)
        for del_doc in changes.deleted_docs:
            doc_id = del_doc["document_id"]
            rel_path = del_doc.get("relative_path", "")
            logger.info("Processing deletion for '%s' (doc_id=%s)", rel_path, doc_id)

            deleted_chunks = self.chroma_sync.delete_document_chunks(document_id=doc_id, relative_path=rel_path)
            report.chroma_chunks_deleted += deleted_chunks

            self.neo4j_sync.delete_document_knowledge(doc_id)

            self.state_manager.remove_document_entry(rel_path)

            report.document_results.append(
                DocumentProcessResult(
                    filename=del_doc.get("filename", Path(rel_path).name),
                    document_id=doc_id,
                    relative_path=rel_path,
                    status="DELETED",
                    chunk_count=del_doc.get("chunk_count", 0),
                )
            )

        # Stage 4: Ingest New & Modified Documents
        # Process new version FIRST; only remove old version AFTER new version is validated.
        docs_to_process = changes.new_docs + changes.modified_docs
        all_new_chunks: list[DocumentChunk] = []
        successfully_processed_modified: list[ScannedDocument] = []

        for doc in docs_to_process:
            status_label = "NEW" if doc in changes.new_docs else "MODIFIED"
            logger.info("--> Ingesting [%s] '%s'...", status_label, doc.filename)

            try:
                extracted_doc = self.extract_documents(doc)

                if not extracted_doc.pages or extracted_doc.total_chars == 0:
                    raise ValueError(f"No extractable text found in PDF '{doc.filename}'")

                chunks = self.chunk_documents(extracted_doc)
                all_new_chunks.extend(chunks)

                graph_res = self.extract_graph_knowledge(chunks)

                val_report = self.validate_graph_knowledge(graph_res)

                neo_res = self.update_neo4j(
                    entities=val_report.valid_entities,
                    relationships=val_report.valid_relationships,
                )
                report.neo4j_nodes_merged += neo_res.get("nodes_merged", 0)
                report.neo4j_relationships_merged += neo_res.get("relationships_merged", 0)

                self.state_manager.update_document_entry(
                    doc=doc,
                    page_count=extracted_doc.total_pages,
                    chunk_count=len(chunks),
                    status="indexed",
                    metadata=extracted_doc.inferred_metadata,
                )

                if status_label == "MODIFIED":
                    successfully_processed_modified.append(doc)

                report.document_results.append(
                    DocumentProcessResult(
                        filename=doc.filename,
                        document_id=doc.document_id,
                        relative_path=doc.relative_path,
                        status=status_label,
                        page_count=extracted_doc.total_pages,
                        chunk_count=len(chunks),
                        extracted_chars=extracted_doc.total_chars,
                        entities_extracted=len(graph_res.entities),
                        relationships_extracted=len(graph_res.relationships),
                        entities_accepted=len(val_report.valid_entities),
                        relationships_accepted=len(val_report.valid_relationships),
                    )
                )

            except Exception as exc:
                logger.error("Failed to ingest '%s': %s", doc.filename, exc, exc_info=True)
                report.failed_count += 1
                report.errors.append(f"{doc.filename}: {exc}")
                report.document_results.append(
                    DocumentProcessResult(
                        filename=doc.filename,
                        document_id=doc.document_id,
                        relative_path=doc.relative_path,
                        status="FAILED",
                        error_message=str(exc),
                    )
                )

        # Stage 5: SAFELY purge old versions for SUCCESSFULLY processed modified docs
        for mod_doc in successfully_processed_modified:
            rel_path = mod_doc.relative_path
            old_doc_id = modified_old_ids.get(rel_path)
            old_rel_path = rel_path

            # Delete old ChromaDB chunks using old doc_id (or old relative path)
            if old_doc_id:
                logger.info(
                    "Removing old version for modified '%s' (old doc_id=%s → new doc_id=%s)",
                    rel_path, old_doc_id, mod_doc.document_id,
                )
                deleted = self.chroma_sync.delete_document_chunks(
                    document_id=old_doc_id,
                    relative_path=old_rel_path,
                )
                report.chroma_chunks_deleted += deleted
                self.neo4j_sync.delete_document_knowledge(old_doc_id)
            else:
                # Fallback: delete by relative path
                deleted = self.chroma_sync.delete_document_chunks(relative_path=old_rel_path)
                report.chroma_chunks_deleted += deleted

        # Stage 6: Update ChromaDB Collection (all new/modified chunks batched)
        if all_new_chunks:
            chroma_res = self.update_chromadb(all_new_chunks)
            report.chroma_chunks_inserted = chroma_res.get("inserted", 0)

        # Stage 7: Synchronize BM25 Lexical Index
        if changes.has_changes or all_new_chunks:
            bm25_res = self.update_bm25(force=True)
            report.bm25_status = "SUCCESS" if bm25_res.get("success") else "FAILED"
            report.bm25_total_chunks = bm25_res.get("total_chunks", 0)
        else:
            report.bm25_status = "UNCHANGED"

        # Stage 8: Save Ingestion Manifest
        if changes.has_changes or successfully_processed_modified:
            self.state_manager.save_manifest()

        # Stage 9: Refresh In-Memory RAG Singletons
        try:
            get_rag_service().refresh()
            try:
                get_bm25_service().load_index()
            except Exception:
                pass
            get_graph_rag_service()
        except Exception as exc:
            logger.debug("Singleton refresh note: %s", exc)

        # Stage 10: Collect Final Database Statistics
        stats = self.validate_ingestion()
        report.chroma_total_count = stats["chroma_count"]
        report.neo4j_total_nodes = stats["neo4j_nodes"]
        report.neo4j_total_relationships = stats["neo4j_relationships"]
        report.neo4j_is_live = stats["neo4j_is_live"]

        logger.info("=========================================")
        logger.info("Ingestion completed in %.2fs", report.duration_seconds)
        logger.info("Status: %s", "SUCCESS" if report.is_success else "ERRORS")
        logger.info("=========================================")

        return self.generate_report(report, start_time)
