"""配置加载。

优先读 aiapi/.env；缺失的键回退读 ../nestjs-api/.env（单一配置源，避免两处维护）。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # aiapi/

# 先加载自己的 .env（存在则优先）
load_dotenv(BASE_DIR / ".env", override=False)

def _get(key: str, default=None):
    return os.environ.get(key, default)


# ---- 服务 ----
AIAPI_PORT = int(_get("AIApi_PORT", "8000"))

# ---- MySQL ----
DB_HOST = _get("DB_HOST", "localhost")
DB_PORT = int(_get("DB_PORT", "3306"))
DB_USERNAME = _get("DB_USERNAME", "root")
DB_PASSWORD = _get("DB_PASSWORD", "")
DB_DATABASE = _get("DB_DATABASE", "itv_all")

# ---- 内部信任边界（nestjs 转发用户信息时携带，防外部伪造 X-User-* 头直打 8000）----
AI_INTERNAL_KEY = _get("AI_INTERNAL_KEY", "")

# ---- DeepSeek ----
DEEPSEEK_API_KEY = _get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = _get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
# 聊天用（agent/ 的对话与工具编排）
DEEPSEEK_MODEL = _get("DEEPSEEK_MODEL", "deepseek-chat")
# 账单看图用（记一笔的拍照识别）：独立于聊天模型，换视觉模型不动聊天。
# 注意 deepseek-chat 也是能被解析到同一个多模态模型上的别名，分开只是为了能单独调。
DEEPSEEK_VISION_MODEL = _get("DEEPSEEK_VISION_MODEL", "deepseek-flash")

# ---- 腾讯云（只剩语音记账：一句话识别）----
# 这几个键原本在 nestjs-api/.env 里（那个文件被 git 跟踪），搬迁到 aiapi/.env
# （被 gitignore）后，密钥不再进版本库。缺任意一个都不拦启动，只在识别时 503。
# 拍照识别已改走 DeepSeek 看图，不再需要腾讯云 —— 所以缺密钥只影响语音记账。
TENCENT_SECRET_ID = _get("TENCENT_SECRET_ID", "")
TENCENT_SECRET_KEY = _get("TENCENT_SECRET_KEY", "")
TENCENT_REGION = _get("TENCENT_REGION", "ap-guangzhou")
TENCENT_ASR_ENGINE = _get("TENCENT_ASR_ENGINE", "16k_zh")

# ---- 账单识别的两个开关（各自管一条链路，互不影响）----
# 语音：ASR 转写后交给 DeepSeek 抽字段；置 0 = 退回纯规则解析（无代码回滚）。
# ⚠️ 它**不影响拍照识别** —— 曾经两者共用一个开关，运维为了省钱的常规操作
#    会连带把拍照识别整条链路关掉，而他不会收到任何提示。
BILL_LLM_FALLBACK = _get("BILL_LLM_FALLBACK", "1") not in ("0", "false", "False", "")
# 图片：拍照识别必须过模型（没有第二条路），置 0 = 该接口 503。
BILL_VISION_ENABLED = _get("BILL_VISION_ENABLED", "1") not in ("0", "false", "False", "")
