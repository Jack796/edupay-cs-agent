import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever
from agent.react_agent import get_agent

vector_store = FAISSVectorStore.load("vector_store")
retriever = RAGRetriever(vector_store, top_k=10, top_n=3)
agent = get_agent(retriever)

questions = [
    "Astrophoria Foundation Year的申请资格要求是什么？",
    "Astrophoria基金会项目中英格兰和威尔士的相关规定是什么？",
]

for q in questions:
    print(f"\n{'='*60}")
    print(f"问题: {q}")
    res = agent.chat(q)
    print(f"回答: {res['answer'][:600]}")
    if res.get('sources'):
        for s in res['sources']:
            print(f"  来源: {s}")
