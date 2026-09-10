"""Baseline GPU benchmark BEFORE optimization changes. Run once before edits."""
import time, sys, gc
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import torch
SEP = "=" * 60
print(SEP)
print("BASELINE BENCHMARKS (BEFORE GPU OPTIMIZATION)")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}")
    print(f"VRAM (baseline): alloc={torch.cuda.memory_allocated(0)/1024**2:.0f}MB, "
          f"reserved={torch.cuda.memory_reserved(0)/1024**2:.0f}MB")
print(SEP)

results = {}

# -------- A. EMBEDDING INGESTION --------
from sentence_transformers import SentenceTransformer
texts = [
    (f"This is agricultural document chunk {i} about tomato crop disease management, "
     "fungicide application schedules, soil nutrient requirements, climate suitability, "
     "integrated pest management practices, and cultivation recommendations for "
     "smallholder farmers in tropical regions.")
    for i in range(1000)
]
for bs in [100, 256, 512]:
    for dev in ["cpu", "cuda"]:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
            _ = m.encode(texts[:10], batch_size=min(bs, 10), show_progress_bar=False)
            gc.collect()
            t0 = time.perf_counter()
            emb = m.encode(texts, batch_size=bs, show_progress_bar=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            vram = torch.cuda.memory_allocated(0) / 1024 ** 2 if dev == "cuda" else 0
            print(f"[EMBED] {dev:4s} bs={bs:3d}: {elapsed_ms:7.0f}ms | {len(texts)/(elapsed_ms/1000):.0f}/s | shape={emb.shape} | VRAM={vram:.0f}MB")
            results[f"embed_{dev}_bs{bs}"] = elapsed_ms
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[EMBED] {dev:4s} bs={bs:3d}: FAILED {e}")
            results[f"embed_{dev}_bs{bs}"] = None

# -------- B. CROSS-ENCODER RERANKER K=20 bs=16 --------
print("")
from sentence_transformers import CrossEncoder
pairs = [
    ("What is treatment for tomato early blight?",
     (f"Tomato early blight symptom {i} requires treatment with fungicide mancozeb "
      "spray every 7 days with proper coverage to control Alternaria solani "
      "pathogen infection in wet humid conditions."))
    for i in range(20)
]
for dev in ["cpu", "cuda"]:
    if dev == "cuda" and not torch.cuda.is_available():
        continue
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        m = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=dev)
        _ = m.predict(pairs[:2], batch_size=2)
        gc.collect()
        t0 = time.perf_counter()
        scores = m.predict(pairs, batch_size=16)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        vram = torch.cuda.memory_allocated(0) / 1024 ** 2 if dev == "cuda" else 0
        print(f"[RERANK] {dev:4s} K=20 bs=16: {elapsed_ms:6.0f}ms | score_range=[{scores.min():.3f},{scores.max():.3f}] | VRAM={vram:.0f}MB")
        results[f"rerank_{dev}_k20_bs16"] = elapsed_ms
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"[RERANK] {dev:4s} K=20 bs=16: FAILED {e}")
        results[f"rerank_{dev}_k20_bs16"] = None

# -------- C. EASYOCR (CPU baseline + GPU if available) --------
print("")
try:
    import numpy as np
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1200, 1600), color="white")
    d = ImageDraw.Draw(img)
    sample_lines = [
        "AgroVision OCR Baseline Test Page",
        "Tomato Disease Management Guide",
        "Early Blight - Caused by Alternaria solani",
        "Treatment: Spray Mancozeb 75% WP at 2.5 g/liter",
        "Repeat every 7-10 days during rainy season",
    ]
    for y, line in enumerate(sample_lines):
        d.text((50, 50 + y * 50), line, fill="black")
    arr = np.array(img)

    import easyocr
    for gpu in [False] + ([True] if torch.cuda.is_available() else []):
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            reader = easyocr.Reader(["en"], gpu=gpu)
            # warmup
            _ = reader.readtext(arr, detail=0)
            t0 = time.perf_counter()
            res = reader.readtext(arr, detail=0)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            print(f"[OCR] gpu={str(gpu):5s} 1 page: {elapsed_ms:.0f}ms | {len(res)} text regions")
            results[f"ocr_gpu{gpu}"] = elapsed_ms
            del reader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[OCR] gpu={gpu}: FAILED: {e}")
except Exception as e:
    print(f"[OCR] MODULE FAILED: {e}")

# -------- D. DUPLICATE EMBEDDING MODEL CHECK --------
print("")
try:
    from ingestion.chroma_sync import ChromaSynchronizer
    from llm.rag_service import RAGService
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cs = ChromaSynchronizer()
    cs_m = cs._get_embedding_model()
    cs_dev = next(cs_m.parameters()).device
    vram_after_cs = torch.cuda.memory_allocated(0) / 1024 ** 2 if torch.cuda.is_available() else 0
    print(f"[DUP] After ChromaSynchronizer: model={cs_dev} | VRAM={vram_after_cs:.0f}MB")

    rag = RAGService()
    rag._initialize()
    vram_after_rag = torch.cuda.memory_allocated(0) / 1024 ** 2 if torch.cuda.is_available() else 0
    duplicate = rag._embedding_model is not cs_m
    rag_dev = next(rag._embedding_model.parameters()).device if rag._embedding_model else None
    extra_mb = vram_after_rag - vram_after_cs
    print(f"[DUP] After RAGService: model={rag_dev} | VRAM={vram_after_rag:.0f}MB | DUPLICATE={duplicate} | EXTRA={extra_mb:.0f}MB")
    results["duplicate_embed_model"] = duplicate
    results["duplicate_extra_vram_mb"] = extra_mb
except Exception as e:
    print(f"[DUP] FAILED: {e}")

# -------- E. KB STATUS CHECK --------
print("")
try:
    from kb_status import main as kb_main
    # don't actually print full report - just check it doesn't crash
    print("[KB-STATUS] module import OK")
except Exception as e:
    print(f"[KB-STATUS] import FAILED: {e}")

print("")
print("BASELINE RESULTS DICT:", results)
print(SEP)
print("BASELINE COMPLETE")
