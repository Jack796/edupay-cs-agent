import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever

# Load store and retriever
store = FAISSVectorStore.load("vector_store")
retriever = RAGRetriever(store, top_k=10, top_n=3)

def test_query(query):
    print(f"\nQuery: {query}")
    results = retriever.retrieve(query)
    print(f"Results Count: {len(results)}")
    for r in results:
        print(f"  - Source: {r.document.metadata.get('filename')} | Uni: {r.document.metadata.get('university')}")

# Test 1: Explicit Oxford
test_query("What are the gap year policies for Oxford?")

# Test 2: Explicit Cambridge (Should NOT return Oxford docs if we don't have Cambridge docs)
test_query("What are the gap year policies for Cambridge?")

# Test 3: General (Should return any relevant doc)
test_query("Tell me about gap year policies.")
