"""
FastAPI 应用入口
挂载 API 路由 + 静态文件（前端）
"""
import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# 确保根目录在 sys.path 中
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from api.routers import chat, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载向量库和 Agent"""
    print("🚀 留学通智能客服系统启动中...")

    # 初始化状态
    app.state.vector_store = None
    app.state.agent = None

    # 尝试加载已有向量库
    store_dir = os.path.join(ROOT_DIR, "vector_store")
    if os.path.exists(os.path.join(store_dir, "index.faiss")):
        try:
            from rag.vector_store import FAISSVectorStore
            from rag.retriever import RAGRetriever
            from agent.react_agent import StudyAbroadAgent

            vector_store = FAISSVectorStore.load(store_dir)
            retriever = RAGRetriever(vector_store, top_k=15, top_n=4)
            app.state.vector_store = vector_store
            app.state.agent = StudyAbroadAgent(retriever)
            print(f"✅ 向量库加载成功（共 {vector_store.size} 个向量）")
            print("✅ Agent 初始化完成")
        except Exception as e:
            print(f"⚠️  向量库加载失败：{e}")
            print("💡 请访问 /api/ingest 重建知识库，或运行 python scripts/ingest.py")
    else:
        print("⚠️  未找到向量库，请先运行：python scripts/ingest.py")

    print("✅ 系统就绪！访问 http://localhost:8000 开始使用")
    yield
    print("🔴 系统关闭")


app = FastAPI(
    title="留学通 - AI智能客服系统",
    description="基于 RAG + LLM + Agent 的留学跨境支付咨询系统",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册 API 路由
app.include_router(chat.router, prefix="/api")
app.include_router(health.router, prefix="/api")

# 挂载前端静态文件
frontend_dir = os.path.join(ROOT_DIR, "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(os.path.join(frontend_dir, "index.html"))
