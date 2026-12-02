"""全局依赖：跨层共享的单例（LLM 客户端）。

API 专用依赖（用户身份解析 / 权限 / 限流）在 api/deps.py；
数据库查询按需建连，见 services/billing_repo.py。
"""
from langchain_core.language_models.chat_models import BaseChatModel

from . import config
from .core.logger import get_logger

logger = get_logger("aiapi.dependencies")

_chat_model: BaseChatModel | None = None


def get_chat_model() -> BaseChatModel:
    """DeepSeek（OpenAI 兼容协议）对话模型，进程级懒加载单例。"""
    global _chat_model
    if _chat_model is None:
        from langchain_openai import ChatOpenAI

        _chat_model = ChatOpenAI(
            model=config.DEEPSEEK_MODEL,
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
            temperature=0.7,
        )
        logger.info(
            "AI model initialized: %s @ %s (apiKey: %s)",
            config.DEEPSEEK_MODEL,
            config.DEEPSEEK_BASE_URL,
            f"set(len={len(config.DEEPSEEK_API_KEY)})" if config.DEEPSEEK_API_KEY else "MISSING",
        )
    return _chat_model
