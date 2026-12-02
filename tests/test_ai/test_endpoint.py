"""端点级测试（TestClient）：转发用户头 → 鉴权/权限/内部密钥/空消息。"""
from fastapi.testclient import TestClient

from app import config
from app.main import app

client = TestClient(app)


def test_no_user_header_401(monkeypatch):
    # 开发模式（未配置内部密钥）下也能独立测用户头校验
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "")
    resp = client.post(
        "/aiapi/ai/chat",
        json={"messages": [{"role": "user", "parts": [{"type": "text", "text": "hi"}]}]},
    )
    assert resp.status_code == 401


def test_disabled_user_403(monkeypatch):
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "")
    resp = client.post(
        "/aiapi/ai/chat",
        headers={"X-User-Id": "annod", "X-User-Enabled": "N"},
        json={"messages": [{"role": "user", "parts": [{"type": "text", "text": "hi"}]}]},
    )
    assert resp.status_code == 403


def test_empty_messages_200(monkeypatch):
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "")
    resp = client.post(
        "/aiapi/ai/chat",
        headers={"X-User-Id": "annod", "X-User-Enabled": "Y"},
        json={"messages": []},
    )
    assert resp.status_code == 200
    assert resp.text == "消息不能为空"


def test_wrong_internal_key_401(monkeypatch):
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "secret-123")
    try:
        resp = client.post(
            "/aiapi/ai/chat",
            headers={"X-User-Id": "annod", "X-User-Enabled": "Y", "X-Ai-Internal-Key": "wrong"},
            json={"messages": [{"role": "user", "parts": [{"type": "text", "text": "hi"}]}]},
        )
        assert resp.status_code == 401
    finally:
        monkeypatch.undo()


def test_correct_internal_key_passes_to_empty(monkeypatch):
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "secret-123")
    try:
        resp = client.post(
            "/aiapi/ai/chat",
            headers={"X-User-Id": "annod", "X-User-Enabled": "Y", "X-Ai-Internal-Key": "secret-123"},
            json={"messages": []},
        )
        assert resp.status_code == 200
        assert resp.text == "消息不能为空"
    finally:
        monkeypatch.undo()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
