"""向量模型单例（自 learnai/app.py 合并）。

- 文档模型：paraphrase-multilingual-MiniLM-L12-v2（中文可用的多语言模型，384 维）
- 图片/文本多模态模型：clip-ViT-B-32（图片向量与描述文本向量同空间）

都是进程内懒加载 + 双重检查锁；sentence-transformers 缺失时只在调用时报 503。
"""
import io
import threading

from ... import config
from ...core.exceptions import RagError
from ...core.logger import get_logger

logger = get_logger("aiapi.rag.embeddings")

_SENTENCE_HINT = (
    "RAG 依赖未安装（sentence-transformers / torch），"
    "请先 pip install -r requirements.txt"
)

_doc_model = None
_doc_lock = threading.Lock()
_clip_model = None
_clip_lock = threading.Lock()


def _load_sentence_transformer(name: str, label: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:  # noqa: BLE001
        raise RagError(_SENTENCE_HINT, 503) from error

    logger.info("[rag] 正在加载%s %s...", label, name)
    model = SentenceTransformer(name)
    logger.info("[rag] %s已加载", label)
    return model


def get_document_model():
    """懒加载文档向量模型。"""
    global _doc_model
    if _doc_model is None:
        with _doc_lock:
            if _doc_model is None:
                _doc_model = _load_sentence_transformer(
                    config.RAG_EMBED_MODEL, "向量模型"
                )
    return _doc_model


def get_clip_model():
    """懒加载 CLIP 图片向量模型。"""
    global _clip_model
    if _clip_model is None:
        with _clip_lock:
            if _clip_model is None:
                _clip_model = _load_sentence_transformer(
                    config.RAG_IMAGE_EMBED_MODEL, "图片向量模型"
                )
    return _clip_model


def _model_dim(model, fallback=None):
    """向量维度；兼容旧版 sentence-transformers 的方法名，避免引用已弃用属性。"""
    for name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        fn = getattr(model, name, None)
        if callable(fn):
            return fn()
    return fallback


def embedding_dim(model=None):
    return _model_dim(model or get_document_model())


def clip_dimension():
    return _model_dim(get_clip_model(), fallback=512)


# ========== 编码 ==========
def encode_document_texts(texts: list[str]) -> list[list[float]]:
    """一批文档分块 → 归一化向量（用于写入 Milvus）。"""
    vectors = get_document_model().encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() for vec in vectors]


def encode_text(text: str) -> list[float]:
    """单条文本 → 归一化向量（文档检索与图片描述检索共用同一文本模型）。

    图片描述（DeepSeek 生成的一句话）也被编码进这个空间，所以「文字搜图」
    本质是「文字搜描述」——查询与描述都走这里，空间一致。
    """
    vector = get_document_model().encode([text], normalize_embeddings=True)[0]
    return [float(value) for value in vector]


def encode_document_query(text: str) -> list[float]:
    """检索问题 → 归一化向量（与文档同空间）。"""
    return encode_text(text)


def encode_image(raw: bytes) -> list[float]:
    """用 CLIP 把图片转成归一化向量。"""
    try:
        from PIL import Image
    except ImportError as error:  # noqa: BLE001
        raise RuntimeError(
            "未安装 Pillow，请先执行 pip install Pillow"
            "（或 pip install -r requirements.txt）"
        ) from error

    image = Image.open(io.BytesIO(raw)).convert("RGB")
    model = get_clip_model()
    vector = model.encode(
        [image], normalize_embeddings=True, show_progress_bar=False
    )[0]
    return [float(value) for value in vector]


