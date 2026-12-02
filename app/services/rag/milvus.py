"""Milvus Lite 客户端与集合管理（自 learnai/app.py 合并）。

三个集合：
- documents       文档分块（多语言 MiniLM 向量，COSINE）
- image_vectors   CLIP 图片向量（以图搜图，COSINE）
- image_captions  图片描述向量（DeepSeek 描述 + 与 documents 同一文本模型，COSINE）

懒加载：pymilvus 缺失时只在调用 RAG 接口时报 503，不影响服务启动。
"""
import os
import threading

from ... import config
from ...core.exceptions import RagError
from ...core.logger import get_logger

logger = get_logger("aiapi.rag.milvus")

_REQUIRED_HINT = (
    "RAG 依赖未安装（pymilvus / milvus-lite），"
    "请先 pip install -r requirements.txt"
)

_client = None
_client_lock = threading.Lock()


def _require_pymilvus():
    try:
        from pymilvus import DataType, MilvusClient
    except ImportError as error:  # noqa: BLE001
        raise RagError(_REQUIRED_HINT, 503) from error
    return DataType, MilvusClient


def _patch_milvus_lite_windows_rename() -> None:
    """兼容 Windows：milvus-lite 的 manifest.save() 用 os.rename(tmp, manifest.json)
    做原子落盘，但 Windows 上目标文件已存在时 os.rename 会抛 FileExistsError，
    导致第二次 flush（以及后续每次写入）失败。这里只替换该模块内的 os.rename
    为等价的 os.replace（原子覆盖），不影响其他代码。"""
    if os.name != "nt":
        return
    try:
        import milvus_lite.storage.manifest as manifest_mod
    except ImportError:
        return

    class _ManifestOsProxy:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def rename(src, dst):
            os.replace(src, dst)

    manifest_mod.os = _ManifestOsProxy()


def get_client():
    """Milvus Lite 客户端单例；首次创建时顺带建好文档集合。"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _patch_milvus_lite_windows_rename()
                _DataType, MilvusClient = _require_pymilvus()
                client = MilvusClient(config.RAG_DB_PATH)
                ensure_document_collection(client)
                _client = client
    return _client


# ========== 集合创建 ==========
def ensure_document_collection(client) -> None:
    """首次使用时创建 documents 集合并建向量索引。"""
    if client.has_collection(config.RAG_DOC_COLLECTION):
        return
    from .embeddings import embedding_dim

    DataType, _MilvusClient = _require_pymilvus()
    dim = embedding_dim()
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("text", DataType.VARCHAR, max_length=8192)
    schema.add_field("source", DataType.VARCHAR, max_length=512)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("file_type", DataType.VARCHAR, max_length=16)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector", index_type="AUTOINDEX", metric_type="COSINE"
    )

    client.create_collection(
        collection_name=config.RAG_DOC_COLLECTION,
        schema=schema,
        index_params=index_params,
    )
    client.load_collection(config.RAG_DOC_COLLECTION)
    logger.info("[rag] 已创建集合 %s（dim=%s）", config.RAG_DOC_COLLECTION, dim)


def ensure_image_collection(client) -> None:
    """创建图片向量集合（CLIP，COSINE）。"""
    if client.has_collection(config.RAG_IMAGE_COLLECTION):
        client.load_collection(config.RAG_IMAGE_COLLECTION)
        return
    from .embeddings import clip_dimension

    DataType, _MilvusClient = _require_pymilvus()
    dim = clip_dimension()
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("pk", DataType.INT64, is_primary=True)
    schema.add_field(
        "image_id", DataType.VARCHAR, max_length=config.RAG_MAX_IMAGE_ID_LEN * 4
    )
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector", index_type="AUTOINDEX", metric_type="COSINE"
    )

    client.create_collection(
        collection_name=config.RAG_IMAGE_COLLECTION,
        schema=schema,
        index_params=index_params,
    )
    client.load_collection(config.RAG_IMAGE_COLLECTION)
    logger.info("[rag] 已创建集合 %s（dim=%s）", config.RAG_IMAGE_COLLECTION, dim)


def drop_caption_collection(client) -> bool:
    """删除描述集合（旧 CLIP 512 维数据无法迁移，只能按新文本模型重建）。

    只删 image_captions：documents 与 image_vectors 保持不动。
    """
    if not client.has_collection(config.RAG_CAPTION_COLLECTION):
        return False
    client.drop_collection(config.RAG_CAPTION_COLLECTION)
    logger.warning(
        "[rag] 已删除旧描述集合 %s（将按当前文本模型重建）",
        config.RAG_CAPTION_COLLECTION,
    )
    return True


def _collection_vector_dim(client, name: str) -> int | None:
    """读取已存在集合的向量维度（读不到时返回 None，不做拦截）。"""
    try:
        info = client.describe_collection(name)
    except Exception:  # noqa: BLE001
        return None
    for field in info.get("fields") or []:
        if field.get("name") == "vector":
            params = field.get("params") or {}
            dim = params.get("dim")
            return int(dim) if dim else None
    return None


def ensure_caption_collection(client) -> None:
    """图片描述向量集合（文本 embedding，与 documents 同一模型），与图片向量集合分开。

    描述集合存的是「DeepSeek 生成的中文描述」的文本向量，文字搜图直接检索它。
    若旧库里已有 CLIP 时代的描述集合（维度不同），给出可执行的迁移提示而不是静默写坏。
    """
    from .embeddings import embedding_dim

    dim = embedding_dim()
    if client.has_collection(config.RAG_CAPTION_COLLECTION):
        actual = _collection_vector_dim(client, config.RAG_CAPTION_COLLECTION)
        if actual is not None and actual != dim:
            raise RagError(
                f"描述向量集合 {config.RAG_CAPTION_COLLECTION} 是旧 CLIP 模型"
                f"（dim={actual}）建立的，当前描述向量使用文本模型（dim={dim}）；"
                "调用 POST /images/reindex-captions?recreate=true 可删除旧集合并重建",
                500,
            )
        client.load_collection(config.RAG_CAPTION_COLLECTION)
        return

    DataType, _MilvusClient = _require_pymilvus()
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("pk", DataType.INT64, is_primary=True)
    schema.add_field(
        "image_id", DataType.VARCHAR, max_length=config.RAG_MAX_IMAGE_ID_LEN * 4
    )
    schema.add_field("caption", DataType.VARCHAR, max_length=4096)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector", index_type="AUTOINDEX", metric_type="COSINE"
    )

    client.create_collection(
        collection_name=config.RAG_CAPTION_COLLECTION,
        schema=schema,
        index_params=index_params,
    )
    client.load_collection(config.RAG_CAPTION_COLLECTION)
    logger.info("[rag] 已创建集合 %s（dim=%s）", config.RAG_CAPTION_COLLECTION, dim)
