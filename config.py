"""Application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.getenv("SECRET_KEY", "dev-agrovision-secret")
DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"

VECTOR_DB = BASE_DIR / "vector_db"
KNOWLEDGE_BASE = BASE_DIR / "data" / "knowledge_base"
MODELS_DIR = BASE_DIR / "models"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Neo4j Graph Database Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Retrieval Fusion Configuration
FUSION_VECTOR_WEIGHT = float(os.getenv("FUSION_VECTOR_WEIGHT", "0.45"))
FUSION_BM25_WEIGHT = float(os.getenv("FUSION_BM25_WEIGHT", "0.30"))
FUSION_GRAPH_WEIGHT = float(os.getenv("FUSION_GRAPH_WEIGHT", "0.25"))

# Cross-Encoder Reranker Configuration
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", None)
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "16"))
RERANKER_CANDIDATE_K = int(os.getenv("RERANKER_CANDIDATE_K", "20"))
RERANKER_FINAL_K = int(os.getenv("RERANKER_FINAL_K", "5"))

# Corrective RAG (CRAG) Configuration
CRAG_RELEVANCE_THRESHOLD = float(os.getenv("CRAG_RELEVANCE_THRESHOLD", "0.60"))
CRAG_MAX_ATTEMPTS = int(os.getenv("CRAG_MAX_ATTEMPTS", "2"))

CRAG_WEIGHT_QUERY = float(os.getenv("CRAG_WEIGHT_QUERY", "0.25"))
CRAG_WEIGHT_CROP = float(os.getenv("CRAG_WEIGHT_CROP", "0.25"))
CRAG_WEIGHT_DISEASE = float(os.getenv("CRAG_WEIGHT_DISEASE", "0.20"))
CRAG_WEIGHT_CONTEXT = float(os.getenv("CRAG_WEIGHT_CONTEXT", "0.10"))
CRAG_WEIGHT_SOURCE = float(os.getenv("CRAG_WEIGHT_SOURCE", "0.10"))
CRAG_WEIGHT_RERANKER = float(os.getenv("CRAG_WEIGHT_RERANKER", "0.10"))

# Evidence Validation Configuration
EVIDENCE_MIN_RELEVANCE = float(os.getenv("EVIDENCE_MIN_RELEVANCE", "0.45"))
EVIDENCE_REQUIRE_PROVENANCE = os.getenv("EVIDENCE_REQUIRE_PROVENANCE", "true").lower() == "true"
EVIDENCE_REQUIRE_CROP_CONSISTENCY = os.getenv("EVIDENCE_REQUIRE_CROP_CONSISTENCY", "true").lower() == "true"
EVIDENCE_REQUIRE_DISEASE_CONSISTENCY = os.getenv("EVIDENCE_REQUIRE_DISEASE_CONSISTENCY", "true").lower() == "true"

# LLM Evidence Synthesis Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "30"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_MAX_VALIDATION_ATTEMPTS = int(os.getenv("LLM_MAX_VALIDATION_ATTEMPTS", "2"))

# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-5")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "")
OPENROUTER_X_TITLE = os.getenv("OPENROUTER_X_TITLE", "AgroVision AI")






