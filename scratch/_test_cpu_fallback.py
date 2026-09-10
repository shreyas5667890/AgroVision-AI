"""CPU Fallback test: force AGROVISION_FORCE_CPU=1 and verify all components use CPU."""
import os, sys
os.environ["AGROVISION_FORCE_CPU"] = "1"

sys.path.insert(0, os.getcwd())
import config
s = config.get_device_summary()
SEP = "=" * 60
print(SEP)
print("CPU FALLBACK TEST (AGROVISION_FORCE_CPU=1)")
print(SEP)
print(f"  torch_device     = {s['torch_device']}")
print(f"  embedding_device = {s['embedding_device']}")
print(f"  reranker_device  = {s['reranker_device']}")
print(f"  ocr_enable_gpu   = {s['ocr_enable_gpu']}")
print(f"  cuda_available?  = {s['cuda_available']} (expected False since FORCE_CPU)")
print(f"  batch_size_gpu   = {s['embed_batch_size_gpu']}")
print(f"  batch_size_cpu   = {s['embed_batch_size_cpu']}")

assert s['torch_device'] == 'cpu', f"FAIL: torch_device expected cpu got {s['torch_device']}"
assert s['embedding_device'] == 'cpu', f"FAIL: embed expected cpu got {s['embedding_device']}"
assert s['reranker_device'] == 'cpu', f"FAIL: reranker expected cpu got {s['reranker_device']}"
assert s['ocr_enable_gpu'] is False, f"FAIL: ocr_gpu expected False got {s['ocr_enable_gpu']}"
print("  [PASS] Device detection correctly forced to CPU")
print("")

# --- Shared embedding singleton on CPU ---
import torch
from embeddings.create_embedding import (
    get_embedding_model, get_embedding_device, encode_texts,
)
import gc; gc.collect()
m = get_embedding_model()
dev = next(m.parameters()).device
print(f"  Embedding model actual device: {dev}")
assert str(dev) == "cpu", f"FAIL: expected cpu got {dev}"
e = encode_texts(["hello world", "agricultural crop management"], batch_size=2)
print(f"  Encoding OK: shape={e.shape}, dtype={e.dtype}")
assert e.shape == (2, 384)
print("  [PASS] Shared embedding singleton works on CPU")
print("")

# --- ChromaSynchronizer uses CPU with bs=100 ---
from ingestion.chroma_sync import ChromaSynchronizer
cs = ChromaSynchronizer()
print(f"  ChromaSynchronizer._embedding_device = {cs._embedding_device}")
print(f"  ChromaSynchronizer.batch_size = {cs.batch_size}")
assert cs._embedding_device == "cpu"
assert cs.batch_size == s['embed_batch_size_cpu'] == 100
print("  [PASS] ChromaSynchronizer uses CPU with batch_size=100")
print("")

# --- OCR reader initializes on CPU ---
from ingestion.pdf_extractor import get_ocr_reader as pe_reader
from ml.soil_pdf_service import get_ocr_reader as sp_reader
pe = pe_reader()
sp = sp_reader()
print(f"  pdf_extractor OCR available: {pe is not None}")
print(f"  soil_pdf_svc  OCR available: {sp is not None}")
print("  [PASS] OCR lazy inits complete (no GPU)")
print("")

# --- CrossEncoder on CPU ---
from retrieval.reranker.reranker import CrossEncoderReranker
rr = CrossEncoderReranker()
print(f"  CrossEncoder resolved device: {rr.device}")
assert rr.device == "cpu", f"FAIL: expected cpu got {rr.device}"
resp = rr.rerank_candidates(
    "what treatment for tomato blight?",
    [{"candidate_id": "c1", "text": "Spray mancozeb fungicide every 7 days."},
     {"candidate_id": "c2", "text": "Copper oxychloride is effective."}],
    final_k=1, batch_size=2,
)
cand_scored = resp.candidates_scored if hasattr(resp, "candidates_scored") else resp.get("candidates_scored")
results = resp.results if hasattr(resp, "results") else resp.get("results", [])
print(f"  CrossEncoder scored={cand_scored}, final_k={len(results)}")
assert cand_scored == 2
assert rr.device == "cpu"
print("  [PASS] CrossEncoder works on CPU")
print("")

# --- RAGService correctly returns same shared singleton on CPU ---
from llm.rag_service import RAGService
rag = RAGService()
print(f"  RAGService available={rag.available}, embed_device={rag._embedding_device}")
if rag.embedding_model is not None:
    shared_same = cs._embedding_model is rag.embedding_model
    print(f"  ChromaSynchronizer & RAGService share same model? {shared_same}")
    assert shared_same, "FAIL: embedding models should be shared singleton"
    print("  [PASS] RAGService reuses shared singleton")
else:
    print("  RAGService embed not loaded (vector DB empty?) — ok.")
print("")

print(SEP)
print("ALL CPU FALLBACK TESTS PASSED")
print(SEP)
