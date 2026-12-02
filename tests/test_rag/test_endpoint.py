"""RAG 端点级测试：入参校验与错误契约（不触发 Milvus / 模型加载）。

响应体沿用 learnai 的 `{"error": ...}` 形状与文案 —— 教程前端按这些字段提示用户。
"""
from fastapi.testclient import TestClient

from app import config
from app.main import app

client = TestClient(app)


def test_upload_without_file_400():
    resp = client.post("/upload")
    assert resp.status_code == 400
    assert resp.json() == {"error": "请用 multipart/form-data 上传 file 字段"}


def test_upload_unsupported_type_400():
    resp = client.post(
        "/upload", files={"file": ("表格.xlsx", b"x", "application/octet-stream")}
    )
    assert resp.status_code == 400
    assert resp.json() == {"error": "仅支持 .pdf, .docx, .txt"}


def test_upload_old_doc_400():
    resp = client.post(
        "/upload", files={"file": ("旧.doc", b"x", "application/msword")}
    )
    assert resp.status_code == 400
    assert resp.json() == {"error": "暂不支持旧版 .doc，请另存为 .docx 后上传"}


def test_upload_empty_txt_400():
    resp = client.post(
        "/upload", files={"file": ("空.txt", b"", "text/plain")}
    )
    assert resp.status_code == 400
    assert resp.json() == {"error": "文件内容为空"}


def test_search_empty_query_400():
    resp = client.post("/search", json={"query": "  "})
    assert resp.status_code == 400
    assert resp.json() == {"error": "缺少 query"}


def test_search_bad_top_k_400():
    resp = client.post("/search", json={"query": "向量库", "top_k": "abc"})
    assert resp.status_code == 400
    assert resp.json() == {"error": "top_k 必须是整数"}


def test_image_search_missing_id_400():
    resp = client.post("/images/search", json={})
    assert resp.status_code == 400
    assert resp.json() == {"error": "缺少 id"}


def test_image_search_by_image_needs_file_or_hash_400():
    resp = client.post("/images/search-by-image")
    assert resp.status_code == 400
    assert resp.json() == {"error": "缺少图片文件或 hash"}


def test_image_search_by_text_empty_query_400():
    resp = client.post("/images/search-by-text", json={"query": ""})
    assert resp.status_code == 400
    assert resp.json() == {"error": "缺少 query 文字描述"}


def test_image_search_by_text_bad_min_cosine_400():
    resp = client.post(
        "/images/search-by-text", json={"query": "猫", "min_cosine": "x"}
    )
    assert resp.status_code == 400
    assert resp.json() == {"error": "min_cosine 必须是数字"}


def test_list_images_bad_limit_400():
    resp = client.get("/images?limit=abc")
    assert resp.status_code == 400
    assert resp.json() == {"error": "limit 必须是整数"}


def test_image_upload_without_file_400():
    resp = client.post("/images", data={"id": "IMG-001"})
    assert resp.status_code == 400
    assert resp.json() == {"error": "请用 multipart/form-data 上传 file 字段"}


def test_image_upload_without_id_400():
    resp = client.post(
        "/images", files={"file": ("a.png", b"\x89PNG\r\n\x1a\nx", "image/png")}
    )
    assert resp.status_code == 400
    assert resp.json() == {"error": "缺少 id，请先填写图片 id"}


def test_image_lookup_missing_id_returns_empty_hits(tmp_path, monkeypatch):
    """按 id 查询不存在的图片：返回空 hits（SQLite 指向临时目录，不污染仓库）。"""
    monkeypatch.setattr(config, "RAG_IMAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(config, "RAG_IMAGE_DB", str(tmp_path / "images.db"))
    resp = client.post("/images/search", json={"id": "IMG-NOT-EXIST"})
    assert resp.status_code == 200
    assert resp.json() == {"id": "IMG-NOT-EXIST", "hits": []}
