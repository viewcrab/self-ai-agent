"""HTTP 控制器（对应 nestjs ai.controller.ts）。

路由 /api/ai/chat：
- 依赖：require_active_user（启用状态判断）→ rate_limit（每用户 10/min）→ 流式响应
- 空 messages → "消息不能为空"
- 异常尾部输出 [AI 服务暂时不可用，请稍后重试]
"""
import logging

from fastapi import APIRouter, Depends
from fastapi.responses import Response, StreamingResponse

from ..deps import CurrentUser, rate_limit, require_active_user
from ..schemas import ChatBody
from ...agent.service import stream_chat_auto

router = APIRouter(prefix="/aiapi/ai", tags=["AI 助手"])

logger = logging.getLogger("aiapi.controller")


@router.post("/chat")
async def chat(
    body: ChatBody,
    user: CurrentUser = Depends(require_active_user),
    _: None = Depends(rate_limit),
):
    if not body.messages:
        return Response(content="消息不能为空", media_type="text/plain; charset=utf-8")

    async def gen():
        try:
            async for token in stream_chat_auto(body.messages, user.id):
                yield token
        except Exception as e:  # noqa: BLE001 —— 安全：仅返回通用错误提示
            logger.error("AI stream error: %s", e, exc_info=True)
            yield "\n[AI 服务暂时不可用，请稍后重试]"

    return StreamingResponse(
        gen(),
        media_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
        },
    )
