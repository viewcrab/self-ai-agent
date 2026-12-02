"""LangGraph 智能体编排 —— call_model → tools_node → END（replyText 直接输出）/ 回喂继续。

- 意图预路由（关键字匹配）在 service，本模块只管命中工具后的流程；
- 节点逻辑在 nodes.py，状态定义在 state.py，本文件负责接线（StateGraph）与执行入口；
- emit 通道：节点输出的 emit 列表经 astream(stream_mode="updates") 逐节点取回，
  保持输出字节与旧 `_stream_with_tool` 完全一致；
- 工具结果含 replyText / 纯文本 → 直接 emit 并走 END（不让 LLM 改写金额/label/图表）；
- 其他结构化结果 → 转 ToolMessage 回喂模型继续（rounds 计数，超限 → 错误尾）。
"""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..api.schemas import UIMessage
from ..core.logger import get_logger
from .nodes import build_nodes
from .router import extract_content
from .sanitize import sanitize_user_input
from .state import AgentState
from .tools.base import AiTool
from .tools.langchain_adapter import build_langchain_tool

logger = get_logger("aiapi.graph")


# ---- 消息转换（对齐旧 _to_openai_messages：user 消息过净化） ----
def _to_langchain_messages(messages: list[UIMessage]) -> list[BaseMessage]:
    """UIMessage → LangChain 消息（v4 parts / v3 content 兼容，user 消息做注入净化）。"""
    out: list[BaseMessage] = []
    for m in messages:
        content = extract_content(m)
        if m.role == "system":
            out.append(SystemMessage(content=content))
        elif m.role == "assistant":
            out.append(AIMessage(content=content))
        else:
            out.append(HumanMessage(content=sanitize_user_input(content)))
    return out


# ---- 图构建（节点定义见 nodes.py，状态定义见 state.py） ----
def _build_graph(llm_with_tools: BaseChatModel, tool: StructuredTool) -> CompiledStateGraph:
    nodes = build_nodes(llm_with_tools, tool)

    builder = StateGraph(AgentState)
    builder.add_node("call_model", nodes["call_model"])
    builder.add_node("tools_node", nodes["tools_node"])
    builder.add_node("too_many", nodes["too_many"])
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges(
        "call_model",
        nodes["route_after_model"],
        {"tools": "tools_node", "end": END, "too_many": "too_many"},
    )
    builder.add_conditional_edges(
        "tools_node",
        nodes["route_after_tools"],
        {"model": "call_model", "end": END},
    )
    builder.add_edge("too_many", END)
    return builder.compile()


# ---- 缓存（图结构可复用；user_id 每次经 state 传入，无共享可变状态） ----
_AGENT_CACHE: tuple[StructuredTool, CompiledStateGraph] | None = None


def _get_agent(ai_tool: AiTool) -> tuple[StructuredTool, CompiledStateGraph]:
    """懒加载：langchain 工具 + ChatOpenAI + 编译图（按 AiTool 实例缓存）。

    LLM 单例来自全局依赖（dependencies.get_chat_model）。
    """
    global _AGENT_CACHE
    if _AGENT_CACHE is None or _AGENT_CACHE[0].name != ai_tool.tool_name:
        from .. import dependencies

        lc_tool = build_langchain_tool(ai_tool)
        llm = dependencies.get_chat_model()
        _AGENT_CACHE = (lc_tool, _build_graph(llm.bind_tools([lc_tool]), lc_tool))
        logger.info("[graph] agent compiled for tool=%s", ai_tool.tool_name)
    return _AGENT_CACHE


async def stream_agent_graph(messages: list[UIMessage], ai_tool: AiTool, user_id: str | None):
    """命中工具后：注入 system prompt → 跑 LangGraph → 逐节点 emit 输出。

    异常直接向上抛，由 controller 的通用兜底输出错误尾部（与旧实现一致）。
    """
    lc_tool, agent = _get_agent(ai_tool)
    lc_messages = _to_langchain_messages(messages)

    # 注入/替换 system prompt 到首位（对齐 TS：替换已存在的 SystemMessage 或 insert(0)）
    system_prompt = ai_tool.load_system_prompt()
    if lc_messages and isinstance(lc_messages[0], SystemMessage):
        lc_messages[0] = SystemMessage(content=system_prompt)
    else:
        lc_messages.insert(0, SystemMessage(content=system_prompt))

    init: AgentState = {
        "messages": lc_messages,
        "rounds": 0,
        "emit": [],
        "user_id": user_id,
        "direct": False,
    }
    async for step in agent.astream(init, stream_mode="updates"):
        for _node, output in step.items():
            if not isinstance(output, dict):
                continue
            for text in output.get("emit") or []:
                if text:
                    yield text
