import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever

# Load store and retriever
store = FAISSVectorStore.load("vector_store")
retriever = RAGRetriever(store, top_k=10, top_n=3)

query = "if i experienced time out of secondary school or college education (over one year), is there any problems when i apply for the university of oxford?"

print(f"Testing query: {query}")
print("-" * 30)

# 1. Check if it passes the filters
is_doc = retriever.if_doc_answer(query)
print(f"if_doc_answer: {is_doc}")

is_similar = retriever.fast_sentence_similarity(query)
print(f"fast_sentence_similarity: {is_similar}")

# 2. Run retrieval
results = retriever.retrieve(query)
print(f"Retrieval results count: {len(results)}")

for i, r in enumerate(results):
    print(f"Result {i+1}:")
    print(f"  Source: {r.document.metadata.get('filename')}")
    print(f"  Score: {r.score}")
    print(f"  Content snippet: {r.document.content[:200]}...")
    print()

# 3. Check context
context = retriever.retrieve_as_context(query)
print(f"Context length: {len(context)}")
