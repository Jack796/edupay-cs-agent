import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever
from agent.react_agent import get_agent

# Initialize
store = FAISSVectorStore.load("vector_store")
retriever = RAGRetriever(store, top_k=10, top_n=3)
agent = get_agent(retriever)

user_query = "if i experienced time out of secondary school or college education (over one year), is there any problems when i apply for the university of oxford?"

print(f"User Query: {user_query}")
print("=" * 60)

response = agent.chat(user_query)

print(f"\nAnswer: {response['answer']}")
print("\nSteps Taken:")
for i, step in enumerate(response['steps']):
    print(f"  Step {i+1}: Tool={step['tool']} | Input={step['input']}")
    print(f"  Observation Output Length: {len(step['output'])}")
