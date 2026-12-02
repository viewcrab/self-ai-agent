"""图片知识库（自 learnai/app.py 合并）。

存储分三处：
- 文件本身：uploaded_images/（uuid 命名，客户端已用 WASM 压缩）
- 元数据：SQLite images.db（id / 文件名 / mime / 尺寸 / phash / caption）
- 向量：Milvus Lite 的 image_vectors（CLIP 图片向量）与 image_captions（描述文本向量）
- 描述：DeepSeek 看图生成一句中文描述（不再使用本地 Qwen2.5-VL）

接口契约（沿用 learnai）：
- POST /images                   上传并绑定 id（同 id 替换），返回图片记录
- POST /images/search            按 id 精确查询
- POST /images/search-by-image   上传图片做 CLIP 相似度搜索（兼容旧 dHash）
- POST /images/search-by-text    文字描述搜图（CLIP 文本向量）
- POST /images/reindex           重建所有图片的 CLIP 向量
- POST /images/reindex-captions  用 Qwen2.5-VL 重新生成描述并写入 Milvus
- GET  /images                   最近入库
- GET  /images/{id}/file         读取图片文件
"""
import io
import json
import os
import sqlite3
import threading
import time
import uuid
from urllib.parse import quote

from ... import config
from ...core.exceptions import RagError
from ...core.logger import get_logger
from . import captions, milvus
from .embeddings import encode_image, encode_text

logger = get_logger("aiapi.rag.images")

IMAGE_EXT = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

_image_lock = threading.Lock()


# ========== SQLite 元数据 ==========
def _image_conn() -> sqlite3.Connection:
    os.makedirs(config.RAG_IMAGE_DIR, exist_ok=True)
    conn = sqlite3.connect(config.RAG_IMAGE_DB, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            mime TEXT NOT NULL,
            width INTEGER,
            height INTEGER,
            size INTEGER NOT NULL,
            original_size INTEGER,
            phash TEXT,
            caption TEXT,
            created_at INTEGER NOT NULL
        )
        """
    )
    # 兼容旧库：补充后加的列
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(images)")}
    if "phash" not in columns:
        conn.execute("ALTER TABLE images ADD COLUMN phash TEXT")
    if "caption" not in columns:
        conn.execute("ALTER TABLE images ADD COLUMN caption TEXT")
    conn.commit()
    return conn


def _optional_int(value):
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _compute_phash(raw: bytes) -> str | None:
    """服务端计算 64 位 dHash（与前端 Canvas 版算法一致）。"""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as image:
            gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            # L 模式下 tobytes() 即按行排列的灰度值，避免 getdata 弃用告警
            pixels = list(gray.tobytes())
        value = ""
        for y in range(8):
            byte = 0
            for x in range(8):
                if pixels[y * 9 + x] > pixels[y * 9 + x + 1]:
                    byte |= 1 << (7 - x)
            value += f"{byte:02x}"
        return value
    except Exception:  # noqa: BLE001
        return None


def backfill_image_hashes() -> None:
    """用服务端算法重算所有图片 phash，保证「上传图片搜索」结果一致。

    启动时调用（main.py 的 lifespan）；images.db 不存在时直接返回。
    """
    if not os.path.exists(config.RAG_IMAGE_DB):
        return
    conn = _image_conn()
    try:
        rows = conn.execute("SELECT id, filename FROM images").fetchall()
        for row in rows:
            path = os.path.join(config.RAG_IMAGE_DIR, row["filename"])
            try:
                with open(path, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            phash = _compute_phash(raw)
            if phash:
                conn.execute(
                    "UPDATE images SET phash = ? WHERE id = ?",
                    (phash, row["id"]),
                )
        conn.commit()
    finally:
        conn.close()


def image_dict(row) -> dict:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "url": f"/images/{quote(row['id'], safe='')}/file",
        "mime": row["mime"],
        "width": row["width"],
        "height": row["height"],
        "size": row["size"],
        "original_size": row["original_size"],
        "phash": row["phash"],
        "caption": row["caption"],
        "created_at": row["created_at"],
    }


def get_image_row(image_id: str):
    conn = _image_conn()
    try:
        return conn.execute(
            "SELECT * FROM images WHERE id = ?", (image_id,)
        ).fetchone()
    finally:
        conn.close()


# ========== Milvus 向量 ==========
def _upsert_image_vector(client, image_id: str, vector: list[float]) -> None:
    milvus.ensure_image_collection(client)
    client.delete(
        config.RAG_IMAGE_COLLECTION,
        filter=f"image_id == {json.dumps(image_id, ensure_ascii=False)}",
    )
    client.insert(
        config.RAG_IMAGE_COLLECTION, [{"image_id": image_id, "vector": vector}]
    )
    client.flush(config.RAG_IMAGE_COLLECTION)


def _upsert_caption(client, image_id: str, caption: str) -> None:
    """把描述文本和它的文本向量一起写入 Milvus（与文档检索同一文本模型）。"""
    milvus.ensure_caption_collection(client)
    client.delete(
        config.RAG_CAPTION_COLLECTION,
        filter=f"image_id == {json.dumps(image_id, ensure_ascii=False)}",
    )
    client.insert(
        config.RAG_CAPTION_COLLECTION,
        [
            {
                "image_id": image_id,
                "caption": caption,
                "vector": encode_text(caption),
            }
        ],
    )
    client.flush(config.RAG_CAPTION_COLLECTION)


def _search_caption_vectors(vector: list[float], top_k: int, min_cosine: float) -> list[dict]:
    """在 Milvus 描述集合中检索，返回带 cosine 与命中描述的图片记录。

    文字搜图走这里 —— 检索的是 DeepSeek 生成的图片描述，而不是 CLIP 图文相似度。
    """
    client = milvus.get_client()
    milvus.ensure_caption_collection(client)
    results = client.search(
        collection_name=config.RAG_CAPTION_COLLECTION,
        data=[vector],
        limit=top_k,
        output_fields=["image_id", "caption"],
        search_params={"metric_type": "COSINE"},
    )

    hits = []
    for hit in results[0]:
        entity = hit.get("entity") or {}
        image_id = entity.get("image_id") or hit.get("image_id")
        row = get_image_row(str(image_id)) if image_id else None
        if row is None:
            continue

        cosine = float(hit["distance"])
        if cosine < min_cosine:
            continue
        item = image_dict(row)
        # 用集合里的描述（保证与命中向量一致），旧记录缺失时回退 SQLite
        item["caption"] = entity.get("caption") or row["caption"]
        item["cosine"] = round(cosine, 4)
        hits.append(item)
    return hits


def _search_image_vectors(vector: list[float], top_k: int, min_cosine: float) -> list[dict]:
    """在 Milvus 图片向量集合中检索（以图搜图），返回带 cosine 的记录列表。"""
    client = milvus.get_client()
    milvus.ensure_image_collection(client)
    results = client.search(
        collection_name=config.RAG_IMAGE_COLLECTION,
        data=[vector],
        limit=top_k,
        output_fields=["image_id"],
        search_params={"metric_type": "COSINE"},
    )

    hits = []
    for hit in results[0]:
        entity = hit.get("entity") or {}
        image_id = entity.get("image_id") or hit.get("image_id")
        row = get_image_row(str(image_id)) if image_id else None
        if row is None:
            continue

        cosine = float(hit["distance"])
        if cosine < min_cosine:
            continue
        item = image_dict(row)
        item["cosine"] = round(cosine, 4)
        hits.append(item)
    return hits


# ========== 上传 ==========
def upload_image(
    *,
    image_id: str,
    filename: str,
    raw: bytes,
    width=None,
    height=None,
    original_size=None,
    phash: str | None = None,
) -> dict:
    """上传（已压缩的）图片并绑定用户输入的 id；同 id 会替换旧记录。"""
    image_id = (image_id or "").strip()
    if not image_id:
        raise RagError("缺少 id，请先填写图片 id", 400)
    if len(image_id) > config.RAG_MAX_IMAGE_ID_LEN:
        raise RagError(f"id 最长 {config.RAG_MAX_IMAGE_ID_LEN} 个字符", 400)

    if not filename:
        raise RagError("请用 multipart/form-data 上传 file 字段", 400)

    ext = os.path.splitext(filename)[1].lower()
    if ext not in IMAGE_EXT:
        raise RagError(f"仅支持图片 {', '.join(IMAGE_EXT)}", 400)

    if not raw:
        raise RagError("图片内容为空", 400)
    if len(raw) > config.RAG_MAX_FILE_SIZE:
        limit_mb = config.RAG_MAX_FILE_SIZE // 1024 // 1024
        raise RagError(f"文件过大，最大 {limit_mb} MB", 413)

    phash = (phash or "").strip().lower()
    if phash:
        try:
            int(phash, 16)
        except ValueError:
            raise RagError("phash 必须是十六进制字符串", 400) from None
    if not phash:
        phash = _compute_phash(raw)

    # 图片转 CLIP 向量（首次会下载 / 加载模型）
    try:
        vector = encode_image(raw)
    except Exception as error:  # noqa: BLE001
        raise RagError(f"图片向量化失败：{error}", 500) from error

    mime = IMAGE_EXT[ext]

    # DeepSeek 看图生成中文描述；失败不阻断上传，只返回提示
    caption = ""
    caption_error = None
    try:
        caption = captions.describe_image(raw, mime)
    except Exception as error:  # noqa: BLE001
        caption_error = str(error)

    created_at = int(time.time())
    width = _optional_int(width)
    height = _optional_int(height)
    original_size = _optional_int(original_size)
    stored_name = f"{uuid.uuid4().hex}{ext}"
    stored_path = os.path.join(config.RAG_IMAGE_DIR, stored_name)

    with _image_lock:
        os.makedirs(config.RAG_IMAGE_DIR, exist_ok=True)
        with open(stored_path, "wb") as fh:
            fh.write(raw)

        conn = _image_conn()
        try:
            existing = conn.execute(
                "SELECT filename FROM images WHERE id = ?", (image_id,)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE images
                    SET filename = ?, mime = ?, width = ?, height = ?,
                        size = ?, original_size = ?, phash = ?, caption = ?,
                        created_at = ?
                    WHERE id = ?
                    """,
                    (
                        stored_name,
                        mime,
                        width,
                        height,
                        len(raw),
                        original_size,
                        phash or None,
                        caption or None,
                        created_at,
                        image_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO images
                        (id, filename, mime, width, height, size,
                         original_size, phash, caption, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        stored_name,
                        mime,
                        width,
                        height,
                        len(raw),
                        original_size,
                        phash or None,
                        caption or None,
                        created_at,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        if existing:
            try:
                os.remove(os.path.join(config.RAG_IMAGE_DIR, existing["filename"]))
            except OSError:
                pass

    # 写入 Milvus 图片向量（失败时记录已保存，可通过重建向量修复）
    try:
        _upsert_image_vector(milvus.get_client(), image_id, vector)
    except Exception as error:  # noqa: BLE001
        raise RagError(
            f"图片已保存，但写入 Milvus 失败：{error}",
            500,
            extra={"id": image_id},
        ) from error

    # 描述文本 + CLIP 文本向量一并写入 Milvus
    if caption:
        try:
            _upsert_caption(milvus.get_client(), image_id, caption)
        except Exception as error:  # noqa: BLE001
            caption_error = caption_error or f"写入描述向量失败：{error}"

    row = get_image_row(image_id)
    payload = image_dict(row)
    payload["replaced"] = bool(existing)
    if caption_error:
        payload["caption_error"] = caption_error
    logger.info(
        "[rag] image upload id=%s size=%s replaced=%s caption=%s",
        image_id, len(raw), bool(existing), bool(caption),
    )
    return payload


# ========== 检索 ==========
def search_by_id(image_id: str) -> dict:
    """按用户输入的 id 精确查询图片记录，返回绑定该 id 的图片信息。"""
    image_id = (image_id or "").strip()
    if not image_id:
        raise RagError("缺少 id", 400)

    row = get_image_row(image_id)
    return {"id": image_id, "hits": [image_dict(row)] if row else []}


def search_by_image_file(raw: bytes, top_k: int, min_cosine: float) -> dict:
    """上传图片用 CLIP 向量在 Milvus 中搜索。"""
    if not raw:
        raise RagError("图片内容为空", 400)
    try:
        vector = encode_image(raw)
    except Exception as error:  # noqa: BLE001
        raise RagError(f"图片向量化失败：{error}", 500) from error

    try:
        hits = _search_image_vectors(vector, top_k, min_cosine)
    except RagError:
        raise
    except Exception as error:  # noqa: BLE001
        raise RagError(f"向量检索失败：{error}", 500) from error

    for item in hits:
        # 按基线归一化：0.5 → 0%，1.0 → 100%
        item["score"] = round(
            max(
                0.0,
                (item["cosine"] - config.RAG_IMAGE_COSINE_BASELINE)
                / (1.0 - config.RAG_IMAGE_COSINE_BASELINE),
            ),
            4,
        )
    return {
        "mode": "vector",
        "top_k": top_k,
        "min_cosine": min_cosine,
        "baseline": config.RAG_IMAGE_COSINE_BASELINE,
        "hits": hits,
    }


def _hamming_distance(left: str, right: str):
    try:
        return bin(int(left, 16) ^ int(right, 16)).count("1")
    except (TypeError, ValueError):
        return None


def search_by_hash(phash: str, threshold: int) -> dict:
    """旧接口兼容：直接传 dHash，按汉明距离找近似图片。"""
    phash = (phash or "").strip().lower()
    if not phash:
        raise RagError("缺少图片文件或 hash", 400)
    try:
        int(phash, 16)
    except ValueError:
        raise RagError("hash 必须是十六进制字符串", 400) from None

    bits = len(phash) * 4
    threshold = max(0, min(threshold, bits))

    conn = _image_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM images WHERE phash IS NOT NULL AND phash != ''"
        ).fetchall()
    finally:
        conn.close()

    hits = []
    for row in rows:
        distance = _hamming_distance(phash, row["phash"])
        if distance is None or distance > threshold:
            continue
        item = image_dict(row)
        item["distance"] = distance
        item["score"] = round(1 - distance / bits, 4)
        hits.append(item)

    hits.sort(key=lambda item: item["distance"])
    return {"hash": phash, "threshold": threshold, "hits": hits[:20]}


def search_by_text(query: str, top_k: int, min_cosine: float) -> dict:
    """文字搜图 = 搜描述：编码 query 后检索 DeepSeek 生成的图片描述集合。

    与 learnai 的区别：不再用 CLIP 文本向量去比图片向量（图文余弦偏低），
    而是把 query 与描述放进同一个文本向量空间比较，命中项直接带回描述原文。
    """
    query = (query or "").strip()
    if not query:
        raise RagError("缺少 query 文字描述", 400)

    try:
        vector = encode_text(query)
    except Exception as error:  # noqa: BLE001
        raise RagError(f"文字向量化失败：{error}", 500) from error

    try:
        hits = _search_caption_vectors(vector, top_k, min_cosine)
    except RagError:
        raise
    except Exception as error:  # noqa: BLE001
        raise RagError(f"向量检索失败：{error}", 500) from error

    span = max(
        1e-6,
        config.RAG_IMAGE_TEXT_COSINE_TOP - config.RAG_IMAGE_TEXT_COSINE_BASELINE,
    )
    for item in hits:
        # 文本-文本余弦：基线 → 0%，TOP 及以上 → 100%
        item["score"] = round(
            max(
                0.0,
                min(
                    1.0,
                    (item["cosine"] - config.RAG_IMAGE_TEXT_COSINE_BASELINE)
                    / span,
                ),
            ),
            4,
        )

    return {
        "mode": "text",
        "query": query,
        "top_k": top_k,
        "min_cosine": min_cosine,
        "baseline": config.RAG_IMAGE_TEXT_COSINE_BASELINE,
        "hits": hits,
    }


# ========== 重建 / 列表 / 文件 ==========
def reindex_images() -> dict:
    """为所有已入库图片重新计算 CLIP 向量并写入 Milvus。"""
    conn = _image_conn()
    try:
        rows = conn.execute("SELECT id, filename FROM images").fetchall()
    finally:
        conn.close()

    client = milvus.get_client()
    try:
        milvus.ensure_image_collection(client)
    except Exception as error:  # noqa: BLE001
        raise RagError(f"初始化图片向量集合失败：{error}", 500) from error

    indexed = 0
    errors: list[str] = []
    for row in rows:
        path = os.path.join(config.RAG_IMAGE_DIR, row["filename"])
        try:
            with open(path, "rb") as fh:
                vector = encode_image(fh.read())
            _upsert_image_vector(client, row["id"], vector)
            indexed += 1
        except Exception as error:  # noqa: BLE001
            errors.append(f"{row['id']}: {error}")

    return {
        "total": len(rows),
        "indexed": indexed,
        "failed": len(errors),
        "errors": errors[:5],
        "collection": config.RAG_IMAGE_COLLECTION,
        "model": config.RAG_IMAGE_EMBED_MODEL,
    }


def reindex_captions(recreate: bool = False) -> dict:
    """为所有历史图片用 DeepSeek 看图重新生成描述并写入 Milvus 描述集合。

    :param recreate: 先删除旧的 image_captions 集合再重建 —— 旧集合是 CLIP 时代
        的 512 维数据，与当前文本模型（384 维）不兼容，迁移时用它一次即可。
        documents / image_vectors 不受影响。
    """
    conn = _image_conn()
    try:
        rows = conn.execute("SELECT id, filename FROM images").fetchall()
    finally:
        conn.close()

    client = milvus.get_client()
    recreated = milvus.drop_caption_collection(client) if recreate else False
    try:
        milvus.ensure_caption_collection(client)
    except Exception as error:  # noqa: BLE001
        raise RagError(f"初始化描述集合失败：{error}", 500) from error

    indexed = 0
    errors: list[str] = []
    for row in rows:
        path = os.path.join(config.RAG_IMAGE_DIR, row["filename"])
        try:
            ext = os.path.splitext(row["filename"])[1].lower()
            mime = IMAGE_EXT.get(ext, "image/jpeg")
            with open(path, "rb") as fh:
                caption = captions.describe_image(fh.read(), mime)
            _upsert_caption(client, row["id"], caption)

            conn = _image_conn()
            try:
                conn.execute(
                    "UPDATE images SET caption = ? WHERE id = ?",
                    (caption, row["id"]),
                )
                conn.commit()
            finally:
                conn.close()
            indexed += 1
        except Exception as error:  # noqa: BLE001
            errors.append(f"{row['id']}: {error}")

    return {
        "total": len(rows),
        "indexed": indexed,
        "failed": len(errors),
        "errors": errors[:5],
        "collection": config.RAG_CAPTION_COLLECTION,
        "model": config.RAG_CAPTION_MODEL,
        "recreated": recreated,
    }


def list_images(limit: int) -> dict:
    """按创建时间倒序返回图片记录，便于展示最近入库内容。"""
    conn = _image_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM images ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()
    return {"items": [image_dict(row) for row in rows]}


def image_file(image_id: str) -> tuple[str, str]:
    """返回 (文件路径, mime)；图片不存在时 404。"""
    row = get_image_row(image_id)
    if row is None:
        raise RagError("图片不存在", 404)
    return os.path.join(config.RAG_IMAGE_DIR, row["filename"]), row["mime"]
