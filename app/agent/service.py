"""AI 核心服务（对应 nestjs ai.service.ts streamChatAuto）。

- 净化：sanitize_user_input（agent/sanitize.py）
- 路由：按注册顺序 match_tool —— 命中工具 → 委托 LangGraph（graph.py）；未命中 → "暂不支持"
- 模型：langchain_openai.ChatOpenAI（DeepSeek），工具经 langchain_adapter 包装后 bind_tools
"""
import json
import logging

from ..api.schemas import UIMessage
from ..core.logger import get_logger
from .router import extract_last_user_text, extract_user_texts, is_color_rule_intent
from .sanitize import sanitize_user_input  # noqa: F401  保持旧的 `service.sanitize_user_input` 出口
from .tools.base import AiTool
from .tools.billing_stats import BillingStatsTool

logger = get_logger("aiapi.service")

# ---- 已注册工具（按注册顺序 is_match）----
REGISTERED_TOOLS: list[AiTool] = [BillingStatsTool()]


# 追问时回看几条历史 user 消息。用户这轮只补颜色规则（"超过80黄色，超过200红色"）
# 时，这句话本身**不含任何统计关键词**，靠本轮匹配必然落空。
CONTEXT_LOOKBACK = 4


def match_tool(messages: list[UIMessage]) -> AiTool | None:
    """按注册顺序匹配工具；本轮不命中时回看最近几轮，支持多轮追问。

    只看最后一条 user 消息会把「追问」全挡在门外：用户上一轮问了"本月每天支出"，
    这一轮补一句"超过80黄色，超过200红色"，本轮文本里一个统计关键词都没有 →
    直接被回"暂不支持该功能"，模型连上下文都看不到，自然也谈不上把颜色规则
    和上次的记录一起推理。所以本轮落空时，用同一会话里最近几轮的命中结果续接。
    """
    last_text = extract_last_user_text(messages)
    for tool in REGISTERED_TOOLS:
        if tool.is_match(last_text):
            return tool

    previous_texts = extract_user_texts(messages)[:-1][-CONTEXT_LOOKBACK:]
    for tool in REGISTERED_TOOLS:
        if any(tool.is_match(t) for t in previous_texts):
            return tool
    return None


async def stream_chat_auto(messages: list[UIMessage], user_id: str | None):
    """统一对话入口（异步生成器，逐块产出）。

    命中工具 → 委托 LangGraph 带工具流程；只说颜色规则但缺统计条件 →
    引导用户补条件；其余未命中 → "暂不支持"，杜绝 AI 被用于无关闲聊/越狱/token 浪费。
    """
    tool = match_tool(messages)
    last_text = extract_last_user_text(messages)
    if tool is None:
        # users 是本次请求里 user 消息的条数：=1 说明客户端只发了这一句（没有会话历史，
        # 追问逻辑无从续接）；prevUsers 是回看窗口里的前几句，用来判断「上一轮到底问了什么」。
        user_texts = extract_user_texts(messages)
        logger.info(
            "[streamChat] route=not-supported（不匹配任何工具） userId=%s users=%d lastUser=%s prevUsers=%s",
            user_id or "anon",
            len(user_texts),
            json.dumps(last_text[:80], ensure_ascii=False),
            json.dumps([t[:40] for t in user_texts[:-1]][-3:], ensure_ascii=False),
        )
        # 只说颜色规则（"超出80黄色，超出200红色"）、又没有可续接的统计上下文：
        # 这不是"不支持的功能"，而是缺信息 —— 直接拒掉会让用户以为颜色功能没了。
        if is_color_rule_intent(last_text):
            logger.info(
                "[streamChat] route=color-rule-guide（只有颜色规则，缺统计条件）userId=%s users=%d",
                user_id or "anon",
                len(user_texts),
            )
            yield (
                "想给哪张图着色？把统计条件一起说给我，例如「本月每天支出，超过80黄色，超过200红色」。\n"
                "也可以先问一句「本月支出多少」，等图表出来后再单独说「超过80黄色，超过200红色」，"
                "我会沿用上一轮的统计条件重新画一张。"
            )
            return
        yield "暂不支持该功能，目前仅支持账单统计查询。你可以尝试问我\"本月支出多少\"、\"按平台统计账单\"等问题。"
        return

    logger.info(
        "[streamChat] 命中工具 %s userId=%s lastUser=%s，进入 LangGraph 带工具流程",
        tool.tool_name,
        user_id or "anon",
        json.dumps(last_text[:80], ensure_ascii=False),
    )
    # 延迟导入，避免模块加载期拉起 LangGraph 依赖链
    from .graph import stream_agent_graph

    async for chunk in stream_agent_graph(messages, tool, user_id):
        yield chunk
