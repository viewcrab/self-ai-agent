"""RAG 路由：文档知识库 + 图片知识库（自 learnai/app.py 合并，Flask → FastAPI）。

路径与请求/响应形状保持 learnai 的契约（教程前端可直接复用，教程见
learnai/docs/image-vector-search-tutorial.md），唯一区别：learnai 的
`GET /health` 在这里是 `GET /rag/health` —— 根路径 /health 已被 AI 服务占用（system.py）。

鉴权：这条线沿用 learnai 的开放设计，不要求 X-User-* 转发头 —— 它是知识库服务，
与 AI 对话/账单识别经 nestjs 转发的鉴权链路相互独立。要收紧时在此路由上加依赖即可。
"""
from typing import Annotated

from fastapi import APIRouter, Body, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse

from ... import config
from ...core.exceptions import RagError
from ...services.rag import documents, images
from ..schemas import (
    ImageIdPayload,
    ImageTextSearchPayload,
    SearchPayload,
    parse_limit,
    parse_min_cosine,
    parse_threshold,
    parse_top_k,
)

router = APIRouter(tags=["RAG 文档与图片"])

_FILE_FIELD_HINT = "请用 multipart/form-data 上传 file 字段"


# ==================== 文档知识库 ====================
@router.post("/upload")
async def upload_document(
    file: Annotated[UploadFile | None, File(description="PDF / DOCX / TXT")] = None,
    replace: Annotated[str | None, Form()] = None,
):
    """上传文档：解析 → 512 字符切分 → 向量化 → 写入 Milvus。

    replace（默认 true）= 同名文件先删旧分块再插入。
    """
    raw = await file.read() if file is not None else b""
    filename = file.filename if file is not None else ""
    if not filename:
        raise RagError(_FILE_FIELD_HINT, 400)
    replace_flag = (replace or "true").lower() not in ("0", "false", "no")
    return documents.upload_document(filename, raw, replace=replace_flag)


@router.post("/search")
async def search_documents(
    payload: Annotated[SearchPayload | None, Body()] = None,
    query: Annotated[str | None, Query()] = None,
):
    """文档分块余弦检索：JSON {"query": "...", "top_k": 5}。"""
    text = ((payload.query if payload else "") or query or "").strip()
    top_k = parse_top_k(payload.top_k if payload else None, 5)
    return documents.search_documents(text, top_k)


# ==================== 图片知识库 ====================
@router.post("/images")
async def upload_image(
    image_id: Annotated[str | None, Form(alias="id")] = None,
    file: Annotated[UploadFile | None, File(description="已压缩的图片")] = None,
    width: Annotated[str | None, Form()] = None,
    height: Annotated[str | None, Form()] = None,
    original_size: Annotated[str | None, Form()] = None,
    phash: Annotated[str | None, Form()] = None,
):
    """上传（客户端已用 WASM 压缩的）图片并绑定 id；同 id 替换旧记录。"""
    if file is not None and not file.filename:
        raise RagError(_FILE_FIELD_HINT, 400)
    raw = await file.read() if file is not None else b""
    return images.upload_image(
        image_id=image_id or "",
        filename=(file.filename if file is not None else ""),
        raw=raw,
        width=width,
        height=height,
        original_size=original_size,
        phash=phash,
    )


@router.post("/images/search")
async def search_image(
    payload: Annotated[ImageIdPayload | None, Body()] = None,
    image_id: Annotated[str | None, Query(alias="id")] = None,
):
    """按用户输入的 id 精确查询图片记录。"""
    return images.search_by_id((payload.id if payload else None) or image_id or "")


@router.post("/images/search-by-image")
async def search_image_by_image(
    request: Request,
    file: Annotated[UploadFile | None, File()] = None,
    hash: Annotated[str | None, Form()] = None,
    top_k: Annotated[str | None, Form()] = None,
    min_cosine: Annotated[str | None, Form()] = None,
    threshold: Annotated[str | None, Form()] = None,
):
    """上传图片做 CLIP 相似度搜索；也兼容旧接口的 dHash（hash / threshold）。"""
    raw = await file.read() if file is not None else b""
    if raw:
        k = parse_top_k(top_k, 10)
        mc = parse_min_cosine(min_cosine, config.RAG_IMAGE_MIN_COSINE)
        return images.search_by_image_file(raw, k, mc)

    # ---- 兼容旧接口：JSON 或 form 里直接传 dHash ----
    phash = hash
    thr = threshold
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            payload = await request.json()
        except ValueError:
            payload = {}
        if isinstance(payload, dict):
            phash = phash or payload.get("hash")
            if thr is None:
                thr = payload.get("threshold")
    return images.search_by_hash(
        (phash or "").strip(), parse_threshold(thr, 10)
    )


@router.post("/images/search-by-text")
async def search_image_by_text(
    payload: Annotated[ImageTextSearchPayload | None, Body()] = None,
    query: Annotated[str | None, Query()] = None,
):
    """文字描述搜图：JSON {"query": "...", "top_k": 10}。"""
    text = ((payload.query if payload else "") or query or "").strip()
    top_k = parse_top_k(payload.top_k if payload else None, 10)
    min_cosine = parse_min_cosine(
        payload.min_cosine if payload else None,
        config.RAG_IMAGE_TEXT_MIN_COSINE,
    )
    return images.search_by_text(text, top_k, min_cosine)


@router.post("/images/reindex")
async def reindex_images():
    """为所有已入库图片重新计算 CLIP 向量并写入 Milvus。"""
    return images.reindex_images()


@router.post("/images/reindex-captions")
async def reindex_captions(recreate: Annotated[bool, Query()] = False):
    """用 DeepSeek 看图重新生成所有图片描述并写入 Milvus。

    `?recreate=true`：先删除旧 image_captions 集合再重建（旧 CLIP 512 维数据
    与当前文本模型不兼容时用一次；documents / image_vectors 不受影响）。
    """
    return images.reindex_captions(recreate=recreate)


@router.get("/images")
async def list_images(limit: Annotated[str | None, Query()] = None):
    """按创建时间倒序返回图片记录（默认 20，最多 100）。"""
    return images.list_images(parse_limit(limit, 20))


@router.get("/images/{image_id:path}/file")
async def image_file(image_id: str):
    """读取图片文件（Flask 版送的是原文件字节，这里用 FileResponse）。"""
    path, mime = images.image_file(image_id)
    return FileResponse(path, media_type=mime)


# ==================== 健康检查 ====================
@router.get("/rag/health")
async def rag_health():
    """原 learnai 的 GET /health：文档集合状态 + 分块数量。"""
    return documents.health_info()
