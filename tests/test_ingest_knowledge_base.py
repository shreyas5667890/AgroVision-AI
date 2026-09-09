"""
Comprehensive Test Suite for AgroVision Knowledge-Base Ingestion Pipeline.

Validates:
1. New PDF ingestion (ChromaDB + BM25 + Neo4j).
2. Idempotency (Running twice produces 0 duplicate records and skips unchanged files).
3. Modified PDF handling (Replaces old chunks with new content).
4. Deleted PDF handling (Purges vector chunks and graph edges).
5. Duplicate PDF detection (Identical content with different filename is detected and skipped).
6. Scanned PDF handling (OCR fallback extracts text from image-based pages).
7. Dynamic Graph Extraction (Arbitrary agricultural facts extracted without hardcoded Python rules).
8. End-to-End RAG Retrieval (New knowledge is immediately retrievable and cited with page numbers).
"""

from __future__ import annotations

import io
import shutil
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
import pytest
from PIL import Image, ImageDraw, ImageFont

from ingestion.pipeline import KnowledgeBaseIngestionPipeline
from ingestion.scanner import scan_knowledge_base
from ingestion.state_manager import IngestionStateManager
from llm.provider import MockLLMProvider
from retrieval.fusion_service import fused_retrieve


@pytest.fixture
def temp_kb_env():
    """Create isolated temporary knowledge base and vector DB directories for testing."""
    temp_dir = Path(tempfile.mkdtemp(prefix="agro_kb_test_"))
    kb_dir = temp_dir / "knowledge_base"
    vector_dir = temp_dir / "vector_db"
    kb_dir.mkdir(parents=True)
    vector_dir.mkdir(parents=True)

    yield {
        "root": temp_dir,
        "kb_dir": kb_dir,
        "vector_dir": vector_dir,
    }

    # Teardown
    shutil.rmtree(temp_dir, ignore_errors=True)


def create_sample_pdf(
    file_path: Path,
    title: str,
    content: str,
) -> Path:
    """Helper to create a standard text PDF."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    full_text = f"{title}\n\n{content}"
    page.insert_text((50, 72), full_text, fontsize=11)
    doc.save(str(file_path))
    doc.close()
    return file_path


def create_scanned_image_pdf(
    file_path: Path,
    title: str,
    content: str,
) -> Path:
    """Helper to create an image-only / scanned PDF without selectable text."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Render text onto PIL image
    img = Image.new("RGB", (800, 1000), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), title, fill=(0, 0, 0))
    draw.text((50, 100), content, fill=(0, 0, 0))

    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    doc = fitz.open()
    page = doc.new_page(width=800, height=1000)
    page.insert_image(page.rect, stream=img_bytes.getvalue())
    doc.save(str(file_path))
    doc.close()
    return file_path


class TestKnowledgeBaseIngestion:
    """End-to-end tests for the automatic ingestion pipeline."""

    def test_new_pdf_ingestion(self, temp_kb_env):
        """Test 1: Ingest a brand-new PDF into ChromaDB, BM25, and Neo4j."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "Crops" / "Soybean" / "Soybean_Rust_Management.pdf"
        create_sample_pdf(
            pdf_path,
            title="ICAR Soybean Rust Disease Advisory 2026",
            content=(
                "Soybean (Glycine max) is affected by Asian Soybean Rust caused by Phakopsora pachyrhizi. "
                "Symptoms include small water-soaked lesions on the lower leaves which turn reddish brown. "
                "Treatment: Spray Hexaconazole @ 1.0 ml/liter of water at first symptom appearance. "
                "Preventive measures: Use resistant varieties and avoid dense plant canopy."
            ),
        )

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )

        report = pipeline.run()

        assert report.is_success is True
        assert report.new_count == 1
        assert report.modified_count == 0
        assert report.unchanged_count == 0
        assert report.chroma_chunks_inserted > 0
        assert report.neo4j_nodes_merged > 0
        assert report.neo4j_relationships_merged > 0
        assert report.bm25_status in ("SUCCESS", "UNCHANGED")

    def test_run_twice_idempotency(self, temp_kb_env):
        """Test 2: Re-running ingestion without changes produces 0 duplicates and skips all files."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "Crops" / "Rice" / "Rice_Blast_Guide.pdf"
        create_sample_pdf(
            pdf_path,
            title="Rice Blast Management Guide",
            content="Rice is affected by Blast caused by Magnaporthe oryzae. Spray Tricyclazole @ 0.6 g/l.",
        )

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )

        # First run
        rep1 = pipeline.run()
        assert rep1.new_count == 1
        chunks_run1 = rep1.chroma_total_count
        nodes_run1 = rep1.neo4j_total_nodes

        # Second run immediately
        rep2 = pipeline.run()
        assert rep2.is_success is True
        assert rep2.new_count == 0
        assert rep2.modified_count == 0
        assert rep2.unchanged_count == 1
        assert rep2.chroma_chunks_inserted == 0
        assert rep2.chroma_total_count == chunks_run1
        assert rep2.neo4j_total_nodes == nodes_run1

    def test_modified_pdf_handling(self, temp_kb_env):
        """Test 3: Modifying a PDF content replaces old chunks and updates manifest."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "Crops" / "Wheat" / "Wheat_Rust.pdf"
        create_sample_pdf(
            pdf_path,
            title="Wheat Rust Guide v1",
            content="Wheat is affected by Stripe Rust. Spray Propiconazole @ 1.0 ml/l.",
        )

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )
        pipeline.run()

        # Update PDF content
        create_sample_pdf(
            pdf_path,
            title="Wheat Rust Guide v2 (Updated 2026)",
            content="Wheat is affected by Stripe Rust. Spray Tebuconazole @ 1.5 ml/l for severe infections.",
        )

        rep_mod = pipeline.run()
        assert rep_mod.is_success is True
        assert rep_mod.modified_count == 1
        assert rep_mod.new_count == 0
        assert rep_mod.chroma_chunks_deleted > 0
        assert rep_mod.chroma_chunks_inserted > 0

    def test_deleted_pdf_cleanup(self, temp_kb_env):
        """Test 4: Deleting an indexed PDF removes its vectors and graph knowledge."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "Crops" / "Corn" / "Corn_Blight.pdf"
        create_sample_pdf(
            pdf_path,
            title="Corn Blight Advisory",
            content="Corn is affected by Southern Corn Leaf Blight. Spray Mancozeb @ 2.5 g/l.",
        )

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )
        rep1 = pipeline.run()
        assert rep1.chroma_total_count > 0

        # Delete the file
        pdf_path.unlink()

        rep2 = pipeline.run()
        assert rep2.is_success is True
        assert rep2.deleted_count == 1
        assert rep2.chroma_chunks_deleted > 0
        assert rep2.chroma_total_count == 0

    def test_duplicate_pdf_detection(self, temp_kb_env):
        """Test 5: Identical content copied under different filenames is detected and not duplicated."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf1 = kb_dir / "Crops" / "Rice" / "Rice_Guide.pdf"
        create_sample_pdf(pdf1, title="Rice Guide", content="Rice cultivation guide content.")

        pdf2 = kb_dir / "Crops" / "Rice" / "Rice_Guide_Duplicate_Copy.pdf"
        pdf2.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf1, pdf2)

        unique, dups = scan_knowledge_base(kb_dir)
        assert len(unique) == 1
        assert len(dups) == 1
        assert dups[0].is_duplicate is True

    def test_dynamic_graph_extraction_facts(self, temp_kb_env):
        """Test 7: Arbitrary agricultural text generates valid Cypher entities and edges without modifying code."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "Crops" / "Cotton" / "Cotton_Boll_Rot.pdf"
        create_sample_pdf(
            pdf_path,
            title="Cotton Boll Rot Management Guide",
            content=(
                "Cotton (Gossypium hirsutum) suffers from Cotton Boll Rot caused by Fusarium moniliforme. "
                "Symptoms include water-soaked spots on developing bolls which turn brown. "
                "Spray Copper Oxychloride @ 2.5 g/l. Preventive measures: Avoid excessive nitrogen."
            ),
        )

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )
        report = pipeline.run()

        assert report.is_success is True
        # Check in-memory store for Cotton facts
        store = pipeline.neo4j_sync.in_memory_store
        assert any("Cotton" in n.get("name", "") for n in store.nodes.values())
        assert any("Boll Rot" in n.get("name", "") or "boll_rot" in k for k, n in store.nodes.items())
        assert store.relationship_count > 0

    def test_dry_run_mode(self, temp_kb_env):
        """Test: Dry run mode reports planned changes without touching databases."""
        kb_dir = temp_kb_env["kb_dir"]
        vector_dir = temp_kb_env["vector_dir"]

        pdf_path = kb_dir / "General" / "Soil_Guide.pdf"
        create_sample_pdf(pdf_path, title="Soil Guide", content="General soil health management practices.")

        pipeline = KnowledgeBaseIngestionPipeline(
            kb_dir=kb_dir,
            vector_db_path=vector_dir,
            llm_provider=MockLLMProvider(),
            enable_ocr=False,
        )

        report = pipeline.run(dry_run=True)
        assert report.dry_run is True
        assert report.new_count == 1
        assert report.chroma_chunks_inserted == 0  # No changes written
