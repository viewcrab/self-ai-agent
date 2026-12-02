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

# ==================== RAG（自 learnai/app.py 合并） ====================
# 文档知识库（PDF/Word/TXT → 切分 → 向量化 → Milvus Lite）+ 图片知识库
# （SQLite 元数据 + CLIP 向量 + Qwen2.5-VL 描述）。全部懒加载：缺依赖只在
# 调用对应接口时报错，不影响 AI 对话与账单识别两条主链路启动。

# ---- 向量库（Milvus Lite，本地文件）----
# 数据文件默认落在 ai-agent/ 根目录，与 learnai 项目的相对布局一致
RAG_DB_PATH = _get("RAG_DB_PATH", str(BASE_DIR / "milvus_demo.db"))
RAG_DOC_COLLECTION = _get("RAG_DOC_COLLECTION", "documents")

# ---- 文档向量化 ----
RAG_EMBED_MODEL = _get("RAG_EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
RAG_CHUNK_SIZE = int(_get("RAG_CHUNK_SIZE", "512"))       # 每段固定字符数
RAG_CHUNK_OVERLAP = int(_get("RAG_CHUNK_OVERLAP", "0"))   # 相邻段重叠字符数，0=严格固定切分
RAG_INSERT_BATCH = int(_get("RAG_INSERT_BATCH", "500"))   # 每批写入 Milvus 的行数
RAG_MAX_FILE_SIZE = int(_get("RAG_MAX_FILE_SIZE", str(50 * 1024 * 1024)))  # 单文件上限 50MB

# ---- 图片知识库 ----
RAG_IMAGE_DIR = _get("RAG_IMAGE_DIR", str(BASE_DIR / "uploaded_images"))
RAG_IMAGE_DB = _get("RAG_IMAGE_DB", str(BASE_DIR / "images.db"))
RAG_IMAGE_COLLECTION = _get("RAG_IMAGE_COLLECTION", "image_vectors")   # CLIP 图片向量
RAG_IMAGE_EMBED_MODEL = _get("RAG_IMAGE_EMBED_MODEL", "clip-ViT-B-32")  # 图片/文本多模态模型
RAG_MAX_IMAGE_ID_LEN = int(_get("RAG_MAX_IMAGE_ID_LEN", "128"))
# CLIP 余弦相似度有约 0.5 的基线（不相关图片也在 0.5~0.6），展示时按基线归一化
RAG_IMAGE_COSINE_BASELINE = float(_get("RAG_IMAGE_COSINE_BASELINE", "0.5"))
RAG_IMAGE_MIN_COSINE = float(_get("RAG_IMAGE_MIN_COSINE", "0.55"))
# 文字搜图（检索 DeepSeek 生成的图片描述）：文本-文本余弦单独一套基线与阈值。
# 描述与 query 都走 documents 的同一个文本模型（MiniLM），0.2 → 0%，0.8 及以上 → 100%，
# 低于 0.3 的命中丢弃（可用请求参数 min_cosine 覆盖）。
RAG_IMAGE_TEXT_COSINE_BASELINE = float(_get("RAG_IMAGE_TEXT_COSINE_BASELINE", "0.2"))
RAG_IMAGE_TEXT_COSINE_TOP = float(_get("RAG_IMAGE_TEXT_COSINE_TOP", "0.8"))
RAG_IMAGE_TEXT_MIN_COSINE = float(_get("RAG_IMAGE_TEXT_MIN_COSINE", "0.3"))

# ---- 图片描述：直接走 DeepSeek 看图（与「记一笔」拍照识别共用密钥/网关）----
# 不再需要本地 torch/transformers 模型；模型名默认沿用账单看图的视觉模型。
RAG_CAPTION_COLLECTION = _get("RAG_CAPTION_COLLECTION", "image_captions")
RAG_CAPTION_MODEL = _get("RAG_CAPTION_MODEL", DEEPSEEK_VISION_MODEL)
RAG_CAPTION_TIMEOUT = float(_get("RAG_CAPTION_TIMEOUT", "20"))

# Hugging Face 镜像（向量模型下载用；HF_ENDPOINT 优先，其次 RAG_HF_ENDPOINT）
# 必须在 sentence-transformers 首次 import 之前设置 —— config 在 app 启动最早期导入。
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = (
        os.environ.get("RAG_HF_ENDPOINT") or "https://hf-mirror.com"
    )
