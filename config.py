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


# =============================================================================
# GPU / Device Configuration — Centralized auto-detection + explicit overrides
# =============================================================================

def _safe_bool_env(name: str, default: bool) -> bool:
    """Parse boolean env var with safe default; unknown strings → default."""
    raw = os.getenv(name, None)
    if raw is None:
        return default
    try:
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        return default


def get_torch_device() -> str:
    """
    Return the default PyTorch device string for GPU-capable ML workloads.

    Resolution order (from highest to lowest priority):
      1. Explicit AGROVISION_FORCE_CPU=1        → 'cpu'
      2. Explicit TORCH_DEVICE env var           → its value (lowercased)
      3. torch.cuda.is_available() is True       → 'cuda'
      4. Otherwise                               → 'cpu'

    Never raises; always returns a valid device string.
    """
    try:
        import torch as _torch
    except Exception:
        return "cpu"

    if _safe_bool_env("AGROVISION_FORCE_CPU", False):
        return "cpu"

    explicit = os.getenv("TORCH_DEVICE") or os.getenv("CUDA_DEVICE")
    if explicit:
        explicit = explicit.strip().lower()
        if explicit.startswith("cuda"):
            try:
                if _torch.cuda.is_available():
                    return explicit
            except Exception:
                pass
            return "cpu"
        if explicit in ("cpu", "mps", "xpu"):
            return explicit
        # Unknown explicit value → fall through to auto

    try:
        if _torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def is_cuda_available() -> bool:
    """Safe CUDA check: respects AGROVISION_FORCE_CPU and import errors."""
    if _safe_bool_env("AGROVISION_FORCE_CPU", False):
        return False
    try:
        import torch as _torch
        return bool(_torch.cuda.is_available())
    except Exception:
        return False


def get_device_name() -> str:
    """Human-readable device name, e.g. 'NVIDIA GeForce RTX 3050 Laptop GPU'. Returns 'CPU' if no GPU."""
    try:
        import torch as _torch
        if is_cuda_available() and _torch.cuda.device_count() > 0:
            return str(_torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "CPU"


def get_vram_mb(device_idx: int = 0) -> tuple[int, int] | None:
    """Return (allocated_mb, reserved_mb) or None if unavailable."""
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            return (
                int(round(_torch.cuda.memory_allocated(device_idx) / 1024 / 1024)),
                int(round(_torch.cuda.memory_reserved(device_idx) / 1024 / 1024)),
            )
    except Exception:
        pass
    return None


# ----- Per-workload device/config overrides (env-var configurable) ------

def _resolve_device_env(var_name: str, default_device: str) -> str:
    """Resolve a per-workload device override; invalid/unknown → default."""
    raw = os.getenv(var_name)
    if not raw:
        return default_device
    dev = raw.strip().lower()
    base_default = get_torch_device()
    if dev in ("cpu", "mps", "xpu"):
        return dev
    if dev.startswith("cuda"):
        if is_cuda_available():
            return dev
        return base_default
    if dev == "auto":
        return base_default
    return base_default


# EMBEDDING_DEVICE  : auto | cpu | cuda[:N]  — SentenceTransformer embeddings
DEFAULT_EMBEDDING_DEVICE = _resolve_device_env("EMBEDDING_DEVICE", get_torch_device())

# RERANKER_DEVICE   : auto | cpu | cuda[:N]  — CrossEncoder reranking
DEFAULT_RERANKER_DEVICE = _resolve_device_env(
    "RERANKER_DEVICE",
    get_torch_device(),
)

# OCR_ENABLE_GPU    : 1/0 (also requires CUDA)
_ocr_gpu_env = os.getenv("OCR_ENABLE_GPU")
if _ocr_gpu_env is not None:
    OCR_ENABLE_GPU = _safe_bool_env("OCR_ENABLE_GPU", False)
else:
    OCR_ENABLE_GPU = is_cuda_available()
# Safety: even if env says true, we still need CUDA to be present
OCR_ENABLE_GPU = bool(OCR_ENABLE_GPU and is_cuda_available())

# Ingestion embedding batch sizes — bigger on GPU, safer on CPU
try:
    EMBED_BATCH_SIZE_INGEST_GPU = int(os.getenv("EMBED_BATCH_SIZE_GPU", "256"))
except Exception:
    EMBED_BATCH_SIZE_INGEST_GPU = 256
try:
    EMBED_BATCH_SIZE_INGEST_CPU = int(os.getenv("EMBED_BATCH_SIZE_CPU", "100"))
except Exception:
    EMBED_BATCH_SIZE_INGEST_CPU = 100


def get_embedding_batch_size(for_device: str | None = None) -> int:
    """Return ingestion embedding batch size for the given device (or current default)."""
    dev = (for_device or DEFAULT_EMBEDDING_DEVICE).lower()
    return EMBED_BATCH_SIZE_INGEST_GPU if dev.startswith("cuda") else EMBED_BATCH_SIZE_INGEST_CPU


def get_device_summary() -> dict:
    """Return a diagnostic summary dict (safe to log — no secrets)."""
    vram = get_vram_mb()
    return {
        "torch_device": get_torch_device(),
        "embedding_device": DEFAULT_EMBEDDING_DEVICE,
        "reranker_device": DEFAULT_RERANKER_DEVICE,
        "ocr_enable_gpu": OCR_ENABLE_GPU,
        "cuda_available": is_cuda_available(),
        "device_name": get_device_name(),
        "vram_allocated_mb": vram[0] if vram else None,
        "vram_reserved_mb": vram[1] if vram else None,
        "embed_batch_size_gpu": EMBED_BATCH_SIZE_INGEST_GPU,
        "embed_batch_size_cpu": EMBED_BATCH_SIZE_INGEST_CPU,
    }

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






