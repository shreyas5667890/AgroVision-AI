"""
AgroVision Knowledge-Base Ingestion Package.
"""

from ingestion.chunker import DocumentChunk, chunk_extracted_document
from ingestion.graph_extractor import DynamicGraphExtractor, ExtractedEntity, ExtractedRelationship
from ingestion.pdf_extractor import ExtractedDocument, PDFExtractor
from ingestion.pipeline import KnowledgeBaseIngestionPipeline
from ingestion.report import IngestionReport
from ingestion.scanner import ScannedDocument, scan_knowledge_base
from ingestion.state_manager import DocumentChangeSet, IngestionStateManager

__all__ = [
    "KnowledgeBaseIngestionPipeline",
    "IngestionStateManager",
    "DocumentChangeSet",
    "PDFExtractor",
    "ExtractedDocument",
    "DocumentChunk",
    "chunk_extracted_document",
    "DynamicGraphExtractor",
    "ExtractedEntity",
    "ExtractedRelationship",
    "IngestionReport",
    "ScannedDocument",
    "scan_knowledge_base",
]
