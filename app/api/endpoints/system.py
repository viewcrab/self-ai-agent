"""系统接口：健康检查。"""
from fastapi import APIRouter

router = APIRouter(tags=["系统"])


@router.get("/health")
async def health():
    return {"status": "ok"}
