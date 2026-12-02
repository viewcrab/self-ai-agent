"""HTTP 控制器 —— 钱多多「记一笔」的拍照识别 / 语音记账。

路由 /api/bill/parse-image 与 /api/bill/parse-voice：
- 依赖：require_active_user（启用状态）→ rate_limit（每用户 10/min，识别是按次计费的）
- 入参：multipart/form-data —— file（必填）、categories（JSON 字符串）、now（秒级时间戳）
- 出参：裸 JSON，字段与 nestjs 的 BillAiParseVo 一一对应（**没有 code/message 信封**，
  那层信封是 nestjs 才有的；这里多说一层会让代理转发变成两套契约）
- 金额没识别到时不返回 amount 键（见 service 的注释），靠 exclude_unset 实现：
  千万别改成 exclude_none —— 那会把必须存在的 categoryId: null 一起抹掉

前端只调 nestjs，不直接调这里；转发时带 X-User-* 与内部密钥。
"""
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ..deps import CurrentUser, rate_limit, require_active_user
from ..schemas import BillParseVo, parse_categories, parse_now
from ...services.bill.service import parse_image, parse_voice

router = APIRouter(prefix="/aiapi/bill", tags=["账单识别"])


@router.post(
    "/parse-image",
    response_model=BillParseVo,
    response_model_exclude_unset=True,
    summary="账单图片识别（DeepSeek 看图 → 记一笔字段）",
)
async def parse_image_route(
    file: Annotated[UploadFile, File(description="票据/支付截图")],
    categories: Annotated[str | None, Form()] = None,
    now: Annotated[str | None, Form()] = None,
    user: CurrentUser = Depends(require_active_user),
    _: None = Depends(rate_limit),
):
    content = await file.read()
    return await parse_image(
        content,
        content_type=file.content_type,
        categories=parse_categories(categories),
        user_id=user.id,
        now_ts=parse_now(now),
    )


@router.post(
    "/parse-voice",
    response_model=BillParseVo,
    response_model_exclude_unset=True,
    summary="语音记账识别（ASR + DeepSeek 抽字段 → 记一笔字段）",
)
async def parse_voice_route(
    file: Annotated[UploadFile, File(description="60 秒内的录音（wav / m4a / mp3）")],
    categories: Annotated[str | None, Form()] = None,
    now: Annotated[str | None, Form()] = None,
    user: CurrentUser = Depends(require_active_user),
    _: None = Depends(rate_limit),
):
    content = await file.read()
    return await parse_voice(
        content,
        content_type=file.content_type,
        filename=file.filename,
        categories=parse_categories(categories),
        user_id=user.id,
        now_ts=parse_now(now),
    )
