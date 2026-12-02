"""文档知识库纯函数单测（不依赖 Milvus / 向量模型）。"""
import pytest

from app.services.rag.documents import (
    _decode_bytes,
    chunk_text,
    clean_text,
    extract_text,
)


def test_decode_utf8_and_gb18030():
    assert _decode_bytes("你好".encode("utf-8")) == "你好"
    assert _decode_bytes("你好".encode("gb18030")) == "你好"


def test_clean_text_strips_and_collapses_blank_lines():
    raw = " 第一行 \r\n\r\n\r\n\r\n第二行  \r\n"
    assert clean_text(raw) == "第一行\n\n第二行"


def test_chunk_text_fixed_size_no_overlap():
    text = "甲" * 1000
    chunks = chunk_text(text, size=512, overlap=0)
    assert [len(c) for c in chunks] == [512, 488]


def test_chunk_text_with_overlap():
    text = "甲" * 100
    chunks = chunk_text(text, size=40, overlap=10)
    # step = 30：start=0/30/60 各取 40 字；60+40 已到末尾，循环终止
    assert [len(c) for c in chunks] == [40, 40, 40]


def test_chunk_text_empty():
    assert chunk_text("   \n\n  ") == []


def test_extract_text_txt():
    raw = "你好，向量数据库".encode("utf-8")
    assert extract_text("资料.txt", raw) == "你好，向量数据库"


def test_extract_text_rejects_doc_and_unknown():
    with pytest.raises(ValueError, match="暂不支持旧版 .doc"):
        extract_text("旧文档.doc", b"x")
    with pytest.raises(ValueError, match="不支持的文件类型"):
        extract_text("表格.xlsx", b"x")
