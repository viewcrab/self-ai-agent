"""AiTool 抽象基类（对应 nestjs ai-tool.interface.ts）。

一个工具封装「意图识别 / prompt 加载 / OpenAI 函数 schema / 执行」四件事。
新增工具：实现本接口并在 service.py 的 REGISTERED_TOOLS 中注册即可。
"""
from abc import ABC, abstractmethod


class AiTool(ABC):
    """AI 工具接口。"""

    tool_name: str
    description: str = ""

    @abstractmethod
    def is_match(self, text: str) -> bool:
        """判断某条文本是否命中本工具意图（关键字路由）。"""

    @abstractmethod
    def load_system_prompt(self) -> str:
        """加载/生成注入到首位的 system prompt（每次调用刷新日期占位符）。"""

    @abstractmethod
    def build_tool_schema(self) -> dict:
        """OpenAI function calling 的 tools[].function schema。"""

    @abstractmethod
    async def execute(self, args: dict, user_id: str | None) -> str:
        """执行工具，返回 JSON 字符串（含 replyText）或纯文本。"""
