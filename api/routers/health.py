"""
健康检查路由
"""
from fastapi import APIRouter, Request
from api.models import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["系统"])
async def health_check(request: Request):
    """系统健康检查"""
    app_state = request.app.state
    kb_size = 0
    if hasattr(app_state, "vector_store") and app_state.vector_store:
        kb_size = app_state.vector_store.size

    return HealthResponse(
        status="healthy",
        kb_size=kb_size,
        model="qwen-plus",
    )
