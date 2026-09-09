#!/usr/bin/env python
"""
AgroVision AI - Unified Knowledge-Base Ingestion CLI.

Single entry point to automatically discover, extract, embed, synchronize ChromaDB,
rebuild BM25, extract dynamic graph knowledge, and update Neo4j.

Usage:
    venv\\Scripts\\python ingest_knowledge_base.py
    venv\\Scripts\\python ingest_knowledge_base.py --dry-run
    venv\\Scripts\\python ingest_knowledge_base.py --force
    venv\\Scripts\\python ingest_knowledge_base.py --document data/knowledge_base/Crops/Rice/guide.pdf
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.pipeline import KnowledgeBaseIngestionPipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AgroVision AI Knowledge-Base Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--kb-dir",
        default="data/knowledge_base",
        help="Path to knowledge-base PDF root directory (default: data/knowledge_base)",
    )
    parser.add_argument(
        "--vector-db",
        default="vector_db",
        help="Path to vector_db directory (default: vector_db)",
    )
    parser.add_argument(
        "--document",
        default=None,
        help="Ingest a specific single PDF document instead of scanning all",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report planned changes without modifying any database",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction and re-indexing of all existing documents",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable EasyOCR fallback for scanned/image PDFs",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable detailed debug logging",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    pipeline = KnowledgeBaseIngestionPipeline(
        kb_dir=args.kb_dir,
        vector_db_path=args.vector_db,
        enable_ocr=not args.no_ocr,
    )

    try:
        report = pipeline.run(
            target_document=args.document,
            dry_run=args.dry_run,
            force=args.force,
        )

        print("\n" + report.format_terminal_summary() + "\n")
        return 0 if report.is_success else 1

    except KeyboardInterrupt:
        print("\n[INFO] Ingestion aborted by user.")
        return 130
    except Exception as exc:
        print(f"\n[FATAL ERROR] Ingestion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
