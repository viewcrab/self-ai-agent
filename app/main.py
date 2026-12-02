"""AI 服务入口（FastAPI）—— 纯入口：创建 app，挂载路由，配置中间件。

- `POST /aiapi/ai/chat`：AI 对话（api/endpoints/chat.py → agent/ 的 LangGraph 编排）
- `POST /aiapi/bill/parse-image|parse-voice`：记一笔的拍照 / 语音识别
  （api/endpoints/bill.py → services/bill 的识别编排）
- RAG（自 learnai 合并，api/endpoints/rag.py → services/rag）：
  `POST /upload`、`POST /search`、`/images/*`、`GET /rag/health`
- `GET /health`：健康检查（api/endpoints/system.py）

行为对齐 nestjs ai.controller.ts：空消息返回"消息不能为空"；异常尾部输出"AI 服务暂时不可用"。
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .api.endpoints import bill, chat, rag, system
from .core.exceptions import register_exception_handlers
from .core.logger import get_logger, setup_logging

setup_logging()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动步骤（自 learnai 迁入）：为历史图片补齐 dHash。

    images.db 不存在 / Pillow 不可用时直接跳过，绝不影响服务启动。
    """
    try:
        from .services.rag.images import backfill_image_hashes

        backfill_image_hashes()
    except Exception as error:  # noqa: BLE001
        get_logger("aiapi.main").warning("[rag] 图片哈希回填失败：%s", error)
    yield


app = FastAPI(title="AI API", lifespan=lifespan)

# CORS：允许所有来源（前端跨端口访问；鉴权/限流在 nestjs 网关与本地依赖中完成）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)
app.include_router(chat.router)
app.include_router(bill.router)
app.include_router(rag.router)
app.include_router(system.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=config.AIAPI_PORT)
