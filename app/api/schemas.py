"""API 请求/响应 Pydantic 模型（合并自原 modules/ai/dto.py 与 modules/bill/dto.py）。

- AI 对话：对齐 nestjs ai.dto.ts —— AI SDK v4 UIMessage 格式
  { messages: [{ id, role, parts: [{type:'text', text}] }] }，同时兼容旧 v3 的 { role, content }。
- 账单识别：字段与 nestjs 的 BillAiParseVo **一一对应，名字不许改** ——
  weiapp 拿到就直接 setAmount/setCategoryId 预填表单，改字段名等于让已发布的
  微应用包失效（微应用是 zip 分发，改一次要全员重装）。
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from ..core.exceptions import BillParseError

# ==================== AI 对话（原 modules/ai/dto.py） ====================

MAX_MESSAGE_LENGTH = 5000  # 单条消息最大字符数
MAX_MESSAGES_COUNT = 50    # 单次对话最多消息条数


class UIMessagePart(BaseModel):
    type: str = Field(..., max_length=200, description="part 类型")
    text: Optional[str] = Field(None, max_length=MAX_MESSAGE_LENGTH, description="文本内容")


class UIMessage(BaseModel):
    id: Optional[str] = Field(None, max_length=100, description="消息 id")
    role: Literal["system", "user", "assistant"] = Field(..., max_length=20, description="消息角色")
    parts: Optional[list[UIMessagePart]] = Field(None, max_length=100, description="parts 数组")
    content: Optional[str] = Field(None, max_length=MAX_MESSAGE_LENGTH, description="v3 兼容 content")

    @field_validator("role")
    @classmethod
    def _check_role(cls, v: str) -> str:
        if len(v) > 20:
            raise ValueError("role 值过长")
        return v


class ChatBody(BaseModel):
    messages: list[UIMessage] = Field(..., description="对话消息数组")

    @field_validator("messages")
    @classmethod
    def _check_count(cls, v: list[UIMessage]) -> list[UIMessage]:
        if len(v) > MAX_MESSAGES_COUNT:
            raise ValueError(f"消息数量不能超过 {MAX_MESSAGES_COUNT} 条")
        return v


# ==================== 账单识别（原 modules/bill/dto.py） ====================


class CategoryRef(BaseModel):
    """用户可用分类（系统公共 ∪ 本人私有），顺序即优先级，由 nestjs 随请求带过来。

    aiapi 不碰分类表：哪些分类对当前用户可用只有 nestjs 知道。
    """

    id: str
    name: str


class BillParseVo(BaseModel):
    """识别结果（图片与语音共用同一形状）"""

    # 金额没识别到时**整个键省略**（不是 null 也不是 0）：
    # 前端用 `amount !== undefined` 判断，给 0 会把用户已输入的金额冲掉。
    # 由 controller 的 response_model_exclude_unset 实现 —— 别忘了它。
    amount: float | None = None
    type: Literal["INPUT", "OUTPUT"]
    billingTime: int
    categoryId: str | None
    categoryName: str | None
    desc: str
    source: Literal["ocr", "asr"]
    confidence: Literal["high", "low"]
    warnings: list[str]
    rawText: str
    # 规则解析 / DeepSeek 兜底（'rule' | 'llm'）。仅用于排查兜底率，
    # **nestjs 不透传**，所以 weiapp 的契约字节不变。
    engine: Literal["rule", "llm"]


def parse_categories(raw: str | None) -> list[CategoryRef]:
    """解析 nestjs 传来的分类列表 JSON 字符串（缺省视为空表）。

    非法输入直接 400：这条路径只有绕过 nestjs 直连才会走到，
    与其猜一个空表让分类静默匹配不上，不如明确报错。
    """
    if not raw or not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise BillParseError("分类列表不是合法 JSON") from None
    if not isinstance(data, list):
        raise BillParseError("分类列表必须是数组")

    out: list[CategoryRef] = []
    for item in data:
        if not isinstance(item, dict):
            raise BillParseError("分类列表的元素必须是对象")
        cid = item.get("id")
        name = item.get("name")
        if not isinstance(cid, str) or not cid or not isinstance(name, str) or not name:
            raise BillParseError("分类列表的元素缺少 id / name")
        out.append(CategoryRef(id=cid, name=name))
    return out


def parse_now(raw: str | None) -> int | None:
    """解析调用方时钟（秒级时间戳字符串）。

    为什么要传：相对日期（今天/昨天/前天）与「保留当前时分秒」都依赖进程本地时区，
    解析从 nestjs 搬到 aiapi 后，若容器 TZ=UTC，一笔 21:30 的账单会跨到前一天。
    传 now 让解析结果与部署时区无关。缺省则回退 aiapi 的本地时间。
    """
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise BillParseError("now 必须是秒级时间戳") from None
    if value <= 0:
        raise BillParseError("now 必须是秒级时间戳")
    return value
