"""图节点逻辑（自原 graph.py 拆出）：call_model / tools_node / too_many + 路由函数。

- call_model：流式请求模型，累积 content + tool_calls；
  有 tool_calls → 丢弃文本缓冲（模型"思考"过程，非正式输出），emit 为空；
  无 tool_calls → emit=[最终文本]（整块输出）
- tools_node：执行工具调用 ——
  - 结果含 replyText → emit.append(replyText) 且 direct=True（→ END，不让 AI 改写）
  - 纯文本结果 → emit.append(结果) 且 direct=True（→ END）
  - 其他结构化结果 / 异常 / 未注册工具 → ToolMessage 回喂模型继续
"""
import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool

from ..core.logger import get_logger
from .state import MAX_ROUNDS, AgentState

logger = get_logger("aiapi.graph")


def build_nodes(llm_with_tools: BaseChatModel, tool: StructuredTool) -> dict:
    """构建绑定到「某个 LLM + 某个工具」的节点函数与路由函数。

    节点是闭包（绑定本次对话的 llm/tool），由 graph._build_graph 接线成 StateGraph。
    """

    async def call_model(state: AgentState) -> dict:
        """流式请求模型：累积 content + tool_calls。"""
        rounds = state.get("rounds", 0)
        content = ""
        tool_calls_acc: dict[int, dict] = {}

        async for chunk in llm_with_tools.astream(state["messages"]):
            if chunk.content:
                content += chunk.content
            for tcc in chunk.tool_call_chunks:
                idx = tcc.get("index", 0)
                acc = tool_calls_acc.get(idx)
                if acc is None:
                    acc = {"id": "", "name": "", "args": ""}
                    tool_calls_acc[idx] = acc
                if tcc.get("id") and not acc["id"]:
                    acc["id"] = tcc["id"]
                if tcc.get("name") and not acc["name"]:
                    acc["name"] = tcc["name"]
                if tcc.get("args"):
                    acc["args"] += tcc["args"]

        # 组装完整 tool_calls（按 index 顺序）；args 解析成 dict 供回喂模型
        tool_calls: list[dict] = []
        for idx in sorted(tool_calls_acc):
            acc = tool_calls_acc[idx]
            args: dict = {}
            if acc["args"]:
                try:
                    parsed = json.loads(acc["args"])
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    args = parsed
            tool_calls.append({
                "name": acc["name"],
                "args": args,
                "id": acc["id"],
                "type": "tool_call",
            })

        out: dict = {
            "messages": [AIMessage(content=content, tool_calls=tool_calls)],
            "rounds": rounds + 1,
        }
        if tool_calls:
            out["emit"] = []
            out["direct"] = False
            logger.info(
                "[graph] call_model round=%s → tool_calls=%s",
                rounds, len(tool_calls),
            )
        else:
            out["emit"] = [content] if content else []
            out["direct"] = True
            logger.info(
                "[graph] call_model round=%s → 无 tool_calls，emit 文本 len=%s",
                rounds, len(content),
            )
        return out

    async def tools_node(state: AgentState) -> dict:
        """执行模型发起的工具调用。"""
        emit: list[str] = [f"\n> 正在调用 {tool.name}...\n\n"]
        msgs: list[BaseMessage] = []

        # 取最后一条带 tool_calls 的 assistant 消息
        tool_calls: list[dict] = []
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.tool_calls:
                tool_calls = msg.tool_calls
                break

        user_id = state.get("user_id")
        for tc in tool_calls:
            tc_id = tc.get("id") or ""
            tname = tc.get("name") or ""
            if tname != tool.name:
                logger.warning("[graph] 发现未注册工具 name=%s，忽略", tname)
                msgs.append(ToolMessage(
                    content=f"未知工具: {tname}，已注册工具: {tool.name}",
                    tool_call_id=tc_id,
                ))
                continue
            try:
                # 注意：传 args dict（传 ToolCall 会返回包装后的 ToolMessage）
                result = await tool.ainvoke(tc.get("args") or {}, {"configurable": {"user_id": user_id}})
            except Exception as e:  # noqa: BLE001 —— 工具异常回塞给模型
                logger.error("[graph] %s 执行失败: %s args=%s", tool.name, e, tc.get("args"))
                msgs.append(ToolMessage(content=f"工具执行失败: {e}", tool_call_id=tc_id))
                continue

            # 解析结果：replyText 直接输出（杜绝 AI 篡改 label）/ 纯文本直接输出 / JSON 回塞
            parsed = None
            try:
                parsed = json.loads(result) if isinstance(result, str) else result
            except json.JSONDecodeError:
                pass
            if parsed is not None and isinstance(parsed, dict) and isinstance(parsed.get("replyText"), str):
                emit.append(parsed["replyText"])
                logger.info("[graph] %s directReply len=%s", tool.name, len(parsed["replyText"]))
                return {"messages": msgs, "emit": emit, "direct": True}
            if parsed is None:
                emit.append(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
                logger.info("[graph] %s 纯文本结果直接输出", tool.name)
                return {"messages": msgs, "emit": emit, "direct": True}
            msgs.append(ToolMessage(
                content=result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
                tool_call_id=tc_id,
                name=tool.name,
            ))

        return {"messages": msgs, "emit": emit, "direct": False}

    async def too_many_node(state: AgentState) -> dict:
        return {"emit": ["\n[已达到最大工具调用轮数，停止迭代]"]}

    def route_after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        has_tools = bool(getattr(last, "tool_calls", None))
        if has_tools and state.get("rounds", 0) > MAX_ROUNDS:
            return "too_many"
        return "tools" if has_tools else "end"

    def route_after_tools(state: AgentState) -> str:
        return "end" if state.get("direct") else "model"

    return {
        "call_model": call_model,
        "tools_node": tools_node,
        "too_many": too_many_node,
        "route_after_model": route_after_model,
        "route_after_tools": route_after_tools,
    }
