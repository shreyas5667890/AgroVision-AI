import sys
from pathlib import Path

# Add project root to sys.path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.rag_retriever import GraphRAGRetriever
from retrieval.graph_service import get_graph_importer
from retrieval.graph_rag_service import graph_retrieve, get_graph_rag_service
from retrieval.fusion_service import fused_retrieve
from retrieval.crag_service import execute_crag
from retrieval.evidence_service import validate_retrieval

print("=" * 60)
print("PART 1 AUDIT: NEO4J AVAILABILITY & BEHAVIOR")
print("=" * 60)

# 1. Check direct connection
conn = Neo4jConnection()
print("1. Neo4jConnection.is_connected():", conn.is_connected())
health = conn.health_check()
print("   Health check connected:", health.get("connected"))
print("   Error (if any):", str(health.get("error") or "")[:100])

# 2. Check GraphRAGRetriever directly
retriever = get_graph_rag_service()
print("\n2. GraphRAGRetriever instance:")
print("   connection.is_connected():", retriever.connection.is_connected())
print("   in_memory_store:", retriever.in_memory_store is not None, "rel_count:", retriever.in_memory_store.relationship_count if retriever.in_memory_store else 0)

# Querying Graph RAG
res = retriever.retrieve({"current_crop": "tomato", "disease_predictions": [{"disease": "Early Blight"}]}, top_k=5)
print("   retriever.retrieve result:")
print("   available:", res.available)
print("   count:", res.count)
print("   error:", res.get("error"))
if res.results:
    sample_f = res.results[0]
    print("   sample fact subject/rel/obj:", sample_f.get("subject"), sample_f.get("relationship"), sample_f.get("object"))
    print("   sample fact provenance source:", sample_f.get("provenance", {}).get("source"))

# 3. Check what happens if in_memory_store is None (pure Neo4j offline)
pure_offline_retriever = GraphRAGRetriever(connection=conn, in_memory_store=None)
offline_res = pure_offline_retriever.retrieve({"current_crop": "tomato", "disease_predictions": [{"disease": "Early Blight"}]}, top_k=5)
print("\n3. Pure offline GraphRAGRetriever (no in-memory store):")
print("   available:", offline_res.available)
print("   count:", offline_res.count)
print("   error:", offline_res.get("error"))

# 4. Check fused_retrieve when Neo4j is offline with in-memory vs pure offline
print("\n4. Fused retrieve behavior:")
fused_res = fused_retrieve({"user_question": "Tomato Early Blight", "current_crop": "tomato", "disease": "Early Blight"}, top_k=5)
print("   fused_res.available:", fused_res.available)
print("   fused_res.errors:", fused_res.errors)
print("   fused_res.metrics:", fused_res.metrics)
