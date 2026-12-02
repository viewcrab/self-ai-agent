"""图片描述 —— 直接调用 DeepSeek 看图模型（与「记一笔」拍照识别同一把密钥/网关）。

替换掉 learnai 原来的 Qwen2.5-VL（transformers 进程内 / Ollama 两种后端）：
- 不再需要 torch / transformers / torchvision 下载与加载几 GB 权重
- 与账单看图识别共用 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL，换网关只改一处
- 模型名默认取 DEEPSEEK_VISION_MODEL（可用 RAG_CAPTION_MODEL 单独覆盖）

描述失败不影响图片入库 —— 调用方（images.upload_image）把异常转成
caption_error 字段返回，可稍后用「重建图片描述」接口补齐。
"""
import base64

from openai import OpenAI

from ... import config
from ...core.exceptions import RagError
from ...core.logger import get_logger

logger = get_logger("aiapi.rag.captions")

CAPTION_PROMPT = (
    "请用一句简洁的中文描述这张图片的主要内容，"
    "突出画面里的物体、文字和场景，只输出一句描述。"
)


def _data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def describe_image(raw: bytes, mime: str) -> str:
    """调用 DeepSeek 看图生成一句中文描述。

    :param raw:  图片原始字节（前端上传的 webp/png/jpg）
    :param mime: 图片真实 mime（调用方按扩展名给出）

    缺密钥 / 上游失败都抛异常，由调用方转成 caption_error 或逐条错误。
    """
    if not config.DEEPSEEK_API_KEY:
        raise RagError("图片描述未配置（缺少 DeepSeek 密钥）", 503)

    # 同步客户端：调用方（上传 / 重建描述）本身是同步的，避免在事件循环里 asyncio.run
    client = OpenAI(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        timeout=config.RAG_CAPTION_TIMEOUT,
        max_retries=0,  # 描述失败不阻断入库，重试交给用户点「重建描述」
    )

    response = client.chat.completions.create(
        model=config.RAG_CAPTION_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": CAPTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": _data_url(raw, mime)},
                    },
                ],
            }
        ],
    )

    caption = (response.choices[0].message.content or "").strip()
    if not caption:
        raise RuntimeError("DeepSeek 没有返回描述内容")
    logger.info("[rag] caption ok len=%s model=%s", len(caption), config.RAG_CAPTION_MODEL)
    return caption
