"""文档知识库（自 learnai/app.py 合并）。

流程：上传文件 → 按扩展名解析文本 → 固定长度切分 → 向量化 → 写入 Milvus Lite。
只保存切分后的文本，不保留原始文件。

接口契约（沿用 learnai）：
- POST /upload   返回 filename / file_type / chars / chunks / replaced_old_chunks /
                 chunk_size / elapsed_seconds
- POST /search   返回 query / top_k / hits[{score, source, file_type, chunk_index, text}]
"""
import io
import json
import os
import time

from ... import config
from ...core.exceptions import RagError
from ...core.logger import get_logger
from . import milvus
from .embeddings import encode_document_query, encode_document_texts

logger = get_logger("aiapi.rag.documents")

SUPPORTED_EXT = {".pdf": "pdf", ".docx": "word", ".txt": "txt"}


# ========== 文本解析 ==========
def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text(filename: str, raw: bytes) -> str:
    """按扩展名解析 PDF / DOCX / TXT，返回纯文本。"""
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".txt":
        return _decode_bytes(raw)

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:  # noqa: BLE001
            raise RagError(
                "RAG 依赖未安装（pypdf），请先 pip install -r requirements.txt", 503
            ) from error

        reader = PdfReader(io.BytesIO(raw))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages)

    if ext == ".docx":
        try:
            from docx import Document
        except ImportError as error:  # noqa: BLE001
            raise RagError(
                "RAG 依赖未安装（python-docx），请先 pip install -r requirements.txt",
                503,
            ) from error

        doc = Document(io.BytesIO(raw))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append("\t".join(cell.text for cell in row.cells))
        return "\n".join(parts)

    if ext == ".doc":
        raise ValueError("暂不支持旧版 .doc，请用 Word 另存为 .docx 后上传")

    raise ValueError(
        f"不支持的文件类型：{ext or '无扩展名'}"
        f"（仅支持 {', '.join(SUPPORTED_EXT)}）"
    )


def clean_text(text: str) -> str:
    lines = [
        line.strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """固定长度切分；overlap=0 时每段正好 size 个字符（最后一段可能不足）。"""
    size = size if size is not None else config.RAG_CHUNK_SIZE
    overlap = overlap if overlap is not None else config.RAG_CHUNK_OVERLAP
    text = clean_text(text)
    if not text:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


# ========== Milvus 写入 / 检索 ==========
def _delete_by_source(client, source: str) -> int:
    expr = f"source == {json.dumps(source, ensure_ascii=False)}"
    try:
        rows = client.query(
            config.RAG_DOC_COLLECTION, filter=expr, output_fields=["count(*)"]
        )
        count = rows[0]["count(*)"] if rows else 0
    except Exception:  # noqa: BLE001
        count = 0
    if count:
        client.delete(config.RAG_DOC_COLLECTION, filter=expr)
        client.flush(config.RAG_DOC_COLLECTION)
    return count


def upload_document(filename: str, raw: bytes, replace: bool = True) -> dict:
    """解析 → 切分 → 向量化 → 写入 Milvus；同名文件默认先删旧分块。"""
    filename = os.path.basename(filename or "")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXT:
        if ext == ".doc":
            raise RagError("暂不支持旧版 .doc，请另存为 .docx 后上传", 400)
        raise RagError(f"仅支持 {', '.join(SUPPORTED_EXT)}", 400)

    if not raw:
        raise RagError("文件内容为空", 400)
    if len(raw) > config.RAG_MAX_FILE_SIZE:
        limit_mb = config.RAG_MAX_FILE_SIZE // 1024 // 1024
        raise RagError(f"文件过大，最大 {limit_mb} MB", 413)

    started = time.time()
    try:
        text = clean_text(extract_text(filename, raw))
    except RagError:
        raise
    except ValueError as error:
        raise RagError(str(error), 400) from error
    except Exception as error:  # noqa: BLE001
        raise RagError(f"解析文件失败：{error}", 400) from error

    chunks = chunk_text(text)
    if not chunks:
        raise RagError(
            "文件里没有可提取的文本（扫描版 PDF 需要先做 OCR）", 400
        )

    client = milvus.get_client()
    client.load_collection(config.RAG_DOC_COLLECTION)

    replaced = _delete_by_source(client, filename) if replace else 0
    vectors = encode_document_texts(chunks)

    file_type = SUPPORTED_EXT[ext]
    rows = [
        {
            "vector": vec,
            "text": chunk,
            "source": filename,
            "chunk_index": i,
            "file_type": file_type,
        }
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    for i in range(0, len(rows), config.RAG_INSERT_BATCH):
        client.insert(
            config.RAG_DOC_COLLECTION, rows[i:i + config.RAG_INSERT_BATCH]
        )
    client.flush(config.RAG_DOC_COLLECTION)

    logger.info(
        "[rag] upload %s type=%s chars=%s chunks=%s replaced=%s",
        filename, file_type, len(text), len(chunks), replaced,
    )
    return {
        "filename": filename,
        "file_type": file_type,
        "chars": len(text),
        "chunks": len(chunks),
        "replaced_old_chunks": replaced,
        "chunk_size": config.RAG_CHUNK_SIZE,
        "elapsed_seconds": round(time.time() - started, 2),
    }


def search_documents(query: str, top_k: int) -> dict:
    """在文档分块集合中做余弦相似度检索。"""
    query = (query or "").strip()
    if not query:
        raise RagError("缺少 query", 400)

    client = milvus.get_client()
    client.load_collection(config.RAG_DOC_COLLECTION)
    vector = encode_document_query(query)

    results = client.search(
        collection_name=config.RAG_DOC_COLLECTION,
        data=[vector],
        limit=top_k,
        output_fields=["text", "source", "chunk_index", "file_type"],
        search_params={"metric_type": "COSINE"},
    )

    hits = []
    for hit in results[0]:
        entity = hit["entity"]
        hits.append({
            "score": round(float(hit["distance"]), 4),
            "source": entity.get("source"),
            "file_type": entity.get("file_type"),
            "chunk_index": entity.get("chunk_index"),
            "text": entity.get("text"),
        })
    logger.info("[rag] search top_k=%s hits=%s", top_k, len(hits))
    return {"query": query, "top_k": top_k, "hits": hits}


def health_info() -> dict:
    """文档集合的健康信息（原 learnai GET /health，现挂在 GET /rag/health）。"""
    from .embeddings import embedding_dim

    client = milvus.get_client()
    client.load_collection(config.RAG_DOC_COLLECTION)
    try:
        rows = client.query(
            config.RAG_DOC_COLLECTION, filter="", output_fields=["count(*)"]
        )
        chunks = rows[0]["count(*)"] if rows else 0
    except Exception as error:  # noqa: BLE001
        raise RagError(str(error), 500) from error

    return {
        "status": "ok",
        "db": config.RAG_DB_PATH,
        "collection": config.RAG_DOC_COLLECTION,
        "chunks": chunks,
        "chunk_size": config.RAG_CHUNK_SIZE,
        "embedding_model": config.RAG_EMBED_MODEL,
        "embedding_dim": embedding_dim(),
    }
