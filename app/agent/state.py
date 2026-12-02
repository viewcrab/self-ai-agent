"""Agent 内部状态定义（LangGraph StateGraph 的 state schema）。"""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

# 单次对话最多几轮工具循环（与旧 maxRounds=5 对齐）
MAX_ROUNDS = 5


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    rounds: int
    emit: list[str]
    user_id: str | None
    direct: bool
