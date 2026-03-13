"""
FastAPI 数据模型定义
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """聊天请求"""
    message: str = Field(..., description="用户消息", min_length=1, max_length=2000)
    session_id: Optional[str] = Field(None, description="会话ID（用于多轮对话）")


class ToolStep(BaseModel):
    """Agent 推理步骤"""
    tool: str
    input: str
    output: str


class Source(BaseModel):
    """检索来源"""
    rank: int
    score: float
    filename: str
    content_preview: str


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: str
    intent: str
    intent_method: str
    confidence: float
    steps: List[ToolStep] = []
    sources: List[Source] = []
    session_id: Optional[str] = None


class IngestRequest(BaseModel):
    """知识库重建请求"""
    data_dir: Optional[str] = Field(None, description="数据目录路径（不填则使用默认）")


class IngestResponse(BaseModel):
    """知识库重建响应"""
    success: bool
    message: str
    doc_count: int = 0
    chunk_count: int = 0


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    kb_size: int
    model: str
    version: str = "1.0.0"
