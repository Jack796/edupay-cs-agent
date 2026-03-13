"""
聊天接口路由
"""
import os
from fastapi import APIRouter, Request, HTTPException
from api.models import ChatRequest, ChatResponse, IngestRequest, IngestResponse, ToolStep, Source

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["对话"])
async def chat(request: Request, body: ChatRequest):
    """
    智能对话接口
    接收用户消息，经过意图识别 + ReAct Agent 处理，返回结构化响应
    """
    agent = request.app.state.agent
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent 未初始化，请先构建知识库")

    try:
        result = agent.chat(body.message)
        return ChatResponse(
            answer=result["answer"],
            intent=result["intent"],
            intent_method=result["intent_method"],
            confidence=result["confidence"],
            steps=[ToolStep(**s) for s in result.get("steps", [])],
            sources=[Source(**s) for s in result.get("sources", [])],
            session_id=body.session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent 处理失败：{str(e)}")


@router.post("/ingest", response_model=IngestResponse, tags=["知识库"])
async def ingest_knowledge_base(request: Request, body: IngestRequest):
    """
    重建知识库接口
    重新加载 data 目录文档，完成切分-向量化-索引构建
    """
    app_state = request.app.state

    data_dir = body.data_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data"
    )

    try:
        from rag.document_loader import load_documents
        from rag.text_splitter import RecursiveTextSplitter
        from rag.vector_store import FAISSVectorStore
        from rag.retriever import RAGRetriever
        from agent.react_agent import StudyAbroadAgent, get_agent

        documents = load_documents(data_dir)
        splitter = RecursiveTextSplitter(chunk_size=512, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        vector_store = FAISSVectorStore()
        vector_store.add_documents(chunks)

        # 持久化
        store_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "vector_store")
        vector_store.save(store_dir)

        # 更新全局状态
        retriever = RAGRetriever(vector_store, top_k=15, top_n=4)
        app_state.vector_store = vector_store
        app_state.agent = StudyAbroadAgent(retriever)

        return IngestResponse(
            success=True,
            message=f"知识库构建成功",
            doc_count=len(documents),
            chunk_count=len(chunks),
        )
    except Exception as e:
        return IngestResponse(success=False, message=f"构建失败：{str(e)}")


@router.delete("/chat/history", tags=["对话"])
async def clear_history(request: Request):
    """清空对话历史"""
    agent = request.app.state.agent
    if agent:
        agent.reset_history()
    return {"message": "对话历史已清空"}
