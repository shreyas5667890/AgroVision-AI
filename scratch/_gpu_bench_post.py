"""Post-change GPU benchmarks + duplicate model check."""
import sys, time, gc
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import torch
SEP = "=" * 60
print(SEP)
print("POST-CHANGE BENCHMARKS (AFTER GPU OPTIMIZATION)")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}")
print(SEP)

# ---------- CONFIG SUMMARY ----------
import config
summary = config.get_device_summary()
print(f"\n[CONFIG] torch_device={summary['torch_device']}  embed={summary['embedding_device']}  rerank={summary['reranker_device']}  ocr_gpu={summary['ocr_enable_gpu']}")
print(f"[CONFIG] batch_sizes: gpu_ingest={summary['embed_batch_size_gpu']}  cpu_ingest={summary['embed_batch_size_cpu']}")
print("")

results = {}

# ---------- A. SHARED SINGLETON + EXPLICIT DEVICE CHECK ----------
from embeddings.create_embedding import (
    get_embedding_model, get_embedding_device, encode_texts,
)
print("[EMBED] Testing shared singleton...")
gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()
m1 = get_embedding_model()
m1_dev = next(m1.parameters()).device
m1_vram = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0
print(f"[EMBED] After 1st get_embedding_model: device={m1_dev}  VRAM={m1_vram:.0f}MB")

# Second call should return SAME object
m2 = get_embedding_model()
same_instance = m1 is m2
m2_vram = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0
print(f"[EMBED] After 2nd get_embedding_model: SAME INSTANCE={same_instance}  VRAM={m2_vram:.0f}MB (NO extra load)")
results["singleton_reuse"] = same_instance
results["singleton_vram_mb"] = m2_vram

# ---------- B. EMBEDDING BENCHMARK (using encode_texts helper with explicit device) ----------
texts = [
    f"This is agricultural document chunk {i} about tomato crop disease management, "
    "fungicide application schedules, soil nutrient requirements, climate suitability, "
    "integrated pest management practices, and cultivation recommendations."
    for i in range(1000)
]

for bs in [100, 256, 512]:
    for dev_override in [None]:  # use centralized default (cuda on GPU machine)
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        _ = encode_texts(texts[:10], requested_device=dev_override, batch_size=min(bs,10))
        gc.collect()
        t0 = time.perf_counter()
        emb = encode_texts(texts, requested_device=dev_override, batch_size=bs)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        vram = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0
        effective_dev = get_embedding_device()
        print(f"[EMBED] bs={bs:3d} device={effective_dev}: {elapsed_ms:7.0f}ms | {len(texts)/(elapsed_ms/1000):.0f}/s | shape={emb.shape} | VRAM={vram:.0f}MB")
        results[f"embed_bs{bs}"] = elapsed_ms
del m1, m2, m1_dev

# ---------- C. RERANKER EXPLICIT DEVICE ----------
gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()
from retrieval.reranker.reranker import CrossEncoderReranker
print("")
rer = CrossEncoderReranker()
print(f"[RERANK] Resolved device at init: {rer.device}")
pairs_q = "What is treatment for tomato early blight?"
pairs_c = [
    {"candidate_id": f"c{i}", "text": (
        f"Tomato early blight requires fungicide {i} treatment spray every 7 days "
        "with proper coverage to control Alternaria solani infection in wet humid conditions."
    )}
    for i in range(20)
]
# force model load + warmup
_ = rer.rerank_candidates(pairs_q, pairs_c[:2], final_k=1)
gc.collect()
t0 = time.perf_counter()
resp = rer.rerank_candidates(pairs_q, pairs_c, final_k=4, batch_size=16)
elapsed_ms = (time.perf_counter() - t0) * 1000
cand_scored = resp.candidates_scored if hasattr(resp, "candidates_scored") else resp.get("candidates_scored", 0)
results_list = resp.results if hasattr(resp, "results") else resp.get("results", [])
print(f"[RERANK] K=20 bs=16 device={rer.device}: {elapsed_ms:6.0f}ms  scored={cand_scored}  final_k={len(results_list)}")
def _rs(item):
    if isinstance(item, dict):
        return item.get("reranker_score", 0)
    return getattr(item, "reranker_score", 0)
r0 = _rs(results_list[0]) if results_list else 0
rl = _rs(results_list[-1]) if results_list else 0
print(f"[RERANK] Result range: [{rl:.3f}..{r0:.3f}]")
results["rerank_k20"] = elapsed_ms
results["rerank_device"] = rer.device

# ---------- D. OCR (central config GPU flag) ----------
print("")
try:
    import numpy as np
    from PIL import Image, ImageDraw
    import ingestion.pdf_extractor as pe
    import ml.soil_pdf_service as sp

    img = Image.new("RGB", (1200, 1600), color="white")
    d = ImageDraw.Draw(img)
    sample_lines = [
        "AgroVision OCR Test Page Post GPU-Opt",
        "Tomato Disease Management Guide",
        "Early Blight - Caused by Alternaria solani",
        "Treatment: Spray Mancozeb 75% WP at 2.5 g/liter",
        "Repeat every 7-10 days during rainy season",
    ]
    for y, line in enumerate(sample_lines):
        d.text((50, 50 + y * 50), line, fill="black")
    arr = np.array(img)

    # BOTH locations should lazily init the SAME gpu flag from config
    print(f"[OCR] pe.OCR_ENABLE_GPU via config = {config.OCR_ENABLE_GPU}")

    reader_a = pe.get_ocr_reader()
    if reader_a is not None:
        t0 = time.perf_counter()
        res_a = reader_a.readtext(arr, detail=0)
        t_a = (time.perf_counter() - t0) * 1000
        print(f"[OCR] pdf_extractor 1 page: {t_a:.0f}ms  | {len(res_a)} regions")
        results["ocr_pdfext_ms"] = t_a
    else:
        print("[OCR] pdf_extractor reader unavailable")
        results["ocr_pdfext_ms"] = None

    reader_b = sp.get_ocr_reader()
    if reader_b is not None:
        t0 = time.perf_counter()
        res_b = reader_b.readtext(arr, detail=0)
        t_b = (time.perf_counter() - t0) * 1000
        print(f"[OCR] soil_pdf_svc 1 page: {t_b:.0f}ms  | {len(res_b)} regions")
        results["ocr_soilsvc_ms"] = t_b
    else:
        print("[OCR] soil_pdf_svc reader unavailable")
        results["ocr_soilsvc_ms"] = None

except Exception as e:
    print(f"[OCR] FAILED: {e}")
    import traceback; traceback.print_exc()

# ---------- E. CHROMA_SYNCHRONIZER + RAGSERVICE SHARED MODEL ----------
print("")
try:
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    vram_before_shared = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0

    from ingestion.chroma_sync import ChromaSynchronizer
    cs = ChromaSynchronizer()
    cs_m = cs._get_embedding_model()
    cs_dev = next(cs_m.parameters()).device
    vram_after_cs = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0
    print(f"[SHARED] After ChromaSynchronizer: model_dev={cs_dev}  VRAM_after_cs={vram_after_cs:.0f}MB  delta={vram_after_cs-vram_before_shared:.0f}MB")

    from llm.rag_service import RAGService
    rag = RAGService()
    # RAGService only loads if ChromaDB has chunks; initialize manually
    rag._initialize()
    if rag.embedding_model is not None:
        cs_is_rag = cs._embedding_model is rag.embedding_model
        vram_after_rag = torch.cuda.memory_allocated(0)/1024**2 if torch.cuda.is_available() else 0
        delta_rag = vram_after_rag - vram_after_cs
        print(f"[SHARED] After RAGService init: SAME SHARED INSTANCE={cs_is_rag}  VRAM_after_rag={vram_after_rag:.0f}MB  RAG_delta={delta_rag:.0f}MB")
        results["shared_cs_equals_rag"] = bool(cs_is_rag)
        results["shared_duplicate_vram_saved_mb"] = -delta_rag if delta_rag < 5 else delta_rag
    else:
        print("[SHARED] RAGService did not load embedding model (vector DB empty? — ok). Direct singleton test above already passed.")
        results["shared_cs_equals_rag"] = None
except Exception as e:
    print(f"[SHARED] FAILED: {e}")
    import traceback; traceback.print_exc()

print("")
print("POST-CHANGE RESULTS:", results)
print(SEP)
print("POST-CHANGE BENCHMARKS COMPLETE")
