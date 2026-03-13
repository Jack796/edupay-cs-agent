"""
Quick verification: search the vector store for Astrophoria content
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import FAISSVectorStore

store = FAISSVectorStore.load("vector_store")
print(f"Total vectors in store: {store.size}")

# Search for something that should be in the Astrophoria PDF
results = store.search("Astrophoria foundation year eligibility", top_k=3)
print(f"\nTop results for 'Astrophoria foundation year eligibility':")
for r in results:
    print(f"  score={r.score:.3f} | file={r.document.metadata.get('filename','?')} | chunk={r.document.metadata.get('chunk_index','?')}")
    print(f"  preview: {r.document.content[:200]}")
    print()
