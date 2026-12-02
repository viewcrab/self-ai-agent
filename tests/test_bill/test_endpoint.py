"""端点级测试：鉴权 / 入参校验 / 响应契约。

响应契约是这条链路里最不能出错的部分：weiapp 是 zip 分发的微应用，
前端已经按 BillAiParseVo 的字段写死了预填逻辑，所以这里逐字段断言 ——
包括「金额没识别到时不返回 amount 这个键」这种容易在重构里被改坏的细节。

图片链路要过模型（没有规则兜底），所以那个模型必须被 stub 掉：真去调一次
DeepSeek 既慢又要密钥，而这层测的是 HTTP 契约，不是模型答得准不准。
"""
import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services.bill import llm, service
from app.services.bill.tencent import Recognizer

client = TestClient(app)

WECHAT_PAY = "\n".join(
    [
        "微信支付",
        "¥128.50",
        "付款成功",
        "收款方：永辉超市",
        "交易时间：2026-09-19 18:32:10",
    ]
)

CATEGORIES = [
    {"id": "sys-food", "name": "餐饮"},
    {"id": "sys-shopping", "name": "购物"},
    {"id": "my-pet", "name": "宠物"},
]

# 契约字段清单（多加一个字段就是改了 weiapp 的契约，必须是有意为之）
VO_KEYS = {
    "amount",
    "type",
    "billingTime",
    "categoryId",
    "categoryName",
    "desc",
    "source",
    "confidence",
    "warnings",
    "rawText",
    "engine",
}

# 真 PNG 魔数开头：图片链路现在会嗅探格式，假字节过不去（那正是它的职责，
# 见 test_image_unsupported_format_400）
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake-image-body"
HEIC_BYTES = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 16


class FakeAsr:
    def __init__(self, text: str):
        self._text = text

    def SentenceRecognition(self, req):
        return SimpleNamespace(Result=self._text)


def use_recognizer(monkeypatch, asr_text: str = "") -> None:
    """语音链路：把真实腾讯云 client 换成假的（不联网、不需要密钥）"""
    monkeypatch.setattr(service, "get_recognizer", lambda: Recognizer(FakeAsr(asr_text)))


def use_vision(monkeypatch, ocr_text: str = WECHAT_PAY, **fields) -> None:
    """图片链路：模型被换成一个「看到 ocr_text 这张图」的固定回答。

    走的是真 `_build_vision_messages` → 真 `_validate`，只有 HTTP 那一跳被换掉 ——
    这样端点测试连「金额摘录校验」那层也一起覆盖了。
    """
    payload = {
        "rawText": ocr_text,
        # 默认拿整段原文当金额摘录：它当然在 rawText 里，因此只校验金额本身
        "amountText": fields.pop("amountText", None) or ocr_text,
        "dateText": fields.pop("dateText", None) or ocr_text,
        **fields,
    }

    async def _fake(messages, **kwargs):
        return json.dumps(payload, ensure_ascii=False)

    monkeypatch.setattr(llm, "_invoke", _fake)


@pytest.fixture(autouse=True)
def _test_env(monkeypatch):
    """开发模式（不校验内部密钥）+ 关掉语音链路的模型（否则测试真去调 DeepSeek）。

    注意这里关的是 `BILL_LLM_FALLBACK`（语音那条），**不是**拍照识别的：
    图片链路必须保持「可用」，再靠 use_vision 把模型换成假的。
    """
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "")
    monkeypatch.setattr(config, "BILL_LLM_FALLBACK", False)
    monkeypatch.setattr(config, "BILL_VISION_ENABLED", True)
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-test")
    yield
    monkeypatch.undo()


def post_image(user: str, **fields):
    data = {"categories": json.dumps(CATEGORIES, ensure_ascii=False), **fields}
    return client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": user},
        files={"file": ("receipt.png", PNG_BYTES, "image/png")},
        data=data,
    )


def post_voice(user: str, filename="record.wav", mime="audio/wav", **fields):
    data = {"categories": json.dumps(CATEGORIES, ensure_ascii=False), **fields}
    return client.post(
        "/aiapi/bill/parse-voice",
        headers={"X-User-Id": user},
        files={"file": (filename, b"fake-audio-bytes", mime)},
        data=data,
    )


# ---- 鉴权 ----


def test_no_user_header_401():
    resp = client.post(
        "/aiapi/bill/parse-image",
        files={"file": ("a.png", PNG_BYTES, "image/png")},
    )
    assert resp.status_code == 401


def test_disabled_user_403():
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-disabled", "X-User-Enabled": "N"},
        files={"file": ("a.png", PNG_BYTES, "image/png")},
    )
    assert resp.status_code == 403


def test_wrong_internal_key_401(monkeypatch):
    monkeypatch.setattr(config, "AI_INTERNAL_KEY", "secret-123")

    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-key", "X-Ai-Internal-Key": "wrong"},
        files={"file": ("a.png", PNG_BYTES, "image/png")},
    )
    assert resp.status_code == 401


# ---- 图片：契约 ----


def test_parse_image_happy_path(monkeypatch):
    use_vision(
        monkeypatch,
        amount=128.5,
        type="OUTPUT",
        categoryId="sys-shopping",
        desc="永辉超市",
    )
    now_ts = int(datetime(2026, 9, 20, 21, 30, 0).timestamp())

    resp = post_image("u-ep-image", now=str(now_ts))

    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == VO_KEYS
    assert body["amount"] == 128.5
    assert body["type"] == "OUTPUT"
    assert body["categoryId"] == "sys-shopping"
    assert body["categoryName"] == "购物"
    assert body["desc"] == "永辉超市"
    # source 仍是 'ocr' —— weiapp 用它显示「图片」，改名等于把照片标成语音
    assert body["source"] == "ocr"
    assert body["confidence"] == "high"
    assert body["warnings"] == []
    assert body["rawText"] == WECHAT_PAY
    # 拍照识别没有「没用模型」的成功路径，engine 恒为 llm
    assert body["engine"] == "llm"
    # 2026-09-19（截图里的交易时间），时分秒沿用 now
    assert datetime.fromtimestamp(body["billingTime"]).day == 19


def test_amount_key_omitted_when_not_recognized(monkeypatch):
    """金额认不出来时**不能**返回 amount（null/0 都会把用户已输入的值冲掉）"""
    use_vision(monkeypatch, ocr_text="今天天气不错")

    resp = post_image("u-ep-noamount")

    assert resp.status_code == 200
    body = resp.json()
    assert "amount" not in body
    assert set(body) == VO_KEYS - {"amount"}
    assert body["categoryId"] is None
    assert body["categoryName"] is None
    assert body["confidence"] == "low"
    assert body["warnings"] == ["没识别出金额，请手动填写", "没能匹配到分类，请自行选择"]


def test_categories_scope_matching(monkeypatch):
    """分类由调用方传入：不在表里的分类匹配不上就留空（aiapi 不查分类表）"""
    use_vision(monkeypatch, ocr_text="滴滴打车 28.00元", amount=28, categoryId="c-traffic")

    with_all = post_image("u-ep-cat1")
    assert with_all.json()["categoryId"] is None  # 表里没有「交通」

    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-cat2"},
        files={"file": ("receipt.png", PNG_BYTES, "image/png")},
        data={"categories": json.dumps([{"id": "c-traffic", "name": "交通"}], ensure_ascii=False)},
    )
    assert resp.json()["categoryId"] == "c-traffic"


def test_now_absent_falls_back_to_server_clock(monkeypatch):
    use_vision(monkeypatch, ocr_text="买菜 30元", amount=30)

    body = post_image("u-ep-nowless").json()

    assert abs(body["billingTime"] - int(datetime.now().timestamp())) < 60


def test_now_controls_relative_dates(monkeypatch):
    """传 now 让「昨天」不依赖服务器时区（容器 TZ=UTC 时差一天）"""
    use_vision(monkeypatch, ocr_text="昨天买菜 30元", amount=30)
    now_ts = int(datetime(2026, 9, 20, 21, 30, 0).timestamp())

    body = post_image("u-ep-rel", now=str(now_ts)).json()

    assert body["billingTime"] == now_ts - 86400


# ---- 图片：入参校验 ----


def test_image_wrong_mime_400():
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-mime"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "仅支持上传图片文件"


def test_image_empty_400():
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-empty"},
        files={"file": ("a.png", b"", "image/png")},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "请上传图片文件"


def test_image_unsupported_format_400():
    """HEIC 老照片：必须在调模型之前就明确说「换格式」，不能让模型去猜"""
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-heic"},
        files={"file": ("receipt.png", HEIC_BYTES, "image/heic")},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "不支持的图片格式，请上传 JPG / PNG 图片或重新截图"


def test_image_no_text_400(monkeypatch):
    """模型说图里没有可读文字时是 400 + 给用户的话（不是 502：重试没用）"""
    use_vision(monkeypatch, ocr_text="")
    assert post_image("u-ep-notext").status_code == 400

    use_vision(monkeypatch, ocr_text="   \n  ")
    resp = post_image("u-ep-notext2")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "图片里没识别到文字，换一张更清晰的图试试"


def test_image_model_failure_502(monkeypatch):
    """模型侧挂了 → 502（让用户稍后重试），而不是一个「已识别但什么都没识别到」的 200"""

    async def _boom(messages, **kwargs):
        raise TimeoutError("deepseek timeout")

    monkeypatch.setattr(llm, "_invoke", _boom)

    resp = post_image("u-ep-model-down")

    assert resp.status_code == 502
    assert resp.json()["detail"] == "图片识别暂时不可用，请稍后重试"


def test_image_no_deepseek_key_503(monkeypatch):
    """缺 DeepSeek 密钥 → 503，文案要指向 DeepSeek（腾讯云与拍照识别无关了）"""
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")

    resp = post_image("u-ep-nokey")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "拍照识别未配置（缺少 DeepSeek 密钥或已停用），请联系管理员"


def test_image_too_large_400():
    """nestjs 的 multer 会先挡（前端看到的是那一条），这条是直连时的兜底"""
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-big"},
        files={"file": ("a.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "图片太大了，请上传 5MB 以内的图片"


def test_categories_invalid_json_400():
    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-badcat"},
        files={"file": ("a.png", PNG_BYTES, "image/png")},
        data={"categories": "not-json"},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "分类列表不是合法 JSON"


def test_categories_wrong_shape_400():
    for raw in ["[1,2]", '[{"id":"a"}]', '{"id":"a","name":"b"}']:
        resp = client.post(
            "/aiapi/bill/parse-image",
            headers={"X-User-Id": "u-ep-badcat2"},
            files={"file": ("a.png", PNG_BYTES, "image/png")},
            data={"categories": raw},
        )
        assert resp.status_code == 400, raw


def test_categories_absent_means_empty_list(monkeypatch):
    use_vision(monkeypatch)

    resp = client.post(
        "/aiapi/bill/parse-image",
        headers={"X-User-Id": "u-ep-nocat"},
        files={"file": ("a.png", PNG_BYTES, "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json()["categoryId"] is None


def test_now_invalid_400():
    resp = post_image("u-ep-badnow", now="昨晚")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "now 必须是秒级时间戳"


# ---- 语音 ----


def test_parse_voice_happy_path(monkeypatch):
    use_recognizer(monkeypatch, asr_text="昨天买菜三十五块")
    now_ts = int(datetime(2026, 9, 20, 21, 30, 0).timestamp())

    resp = post_voice("u-ep-voice", now=str(now_ts))

    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == VO_KEYS
    assert body["amount"] == 35
    assert body["source"] == "asr"
    assert body["categoryId"] == "sys-food"
    # 测试环境关掉了 BILL_LLM_FALLBACK → 纯规则，engine=rule
    assert body["engine"] == "rule"
    assert datetime.fromtimestamp(body["billingTime"]).day == 19


def test_voice_no_text_400(monkeypatch):
    use_recognizer(monkeypatch, asr_text="   ")

    resp = post_voice("u-ep-voice-empty")

    assert resp.status_code == 400
    assert resp.json()["detail"] == "没听清，请靠近麦克风再说一次"


def test_voice_webm_400(monkeypatch):
    """webm 明确报错（前端录音必须自己编码 16k wav）"""
    use_recognizer(monkeypatch, asr_text="买菜 30元")

    resp = post_voice("u-ep-webm", filename="record.webm", mime="audio/webm")

    assert resp.status_code == 400
    assert resp.json()["detail"] == "当前环境录出的 webm 格式不被识别服务支持，请在 App 内使用语音记账"


def test_voice_unknown_format_400(monkeypatch):
    use_recognizer(monkeypatch, asr_text="买菜 30元")

    resp = post_voice("u-ep-flac", filename="record.flac", mime="audio/flac")

    assert resp.status_code == 400
    assert resp.json()["detail"] == "不支持的音频格式，请上传 wav / m4a / mp3 录音"


def test_voice_wrong_mime_400(monkeypatch):
    use_recognizer(monkeypatch, asr_text="买菜 30元")

    resp = post_voice("u-ep-notaudio", filename="a.txt", mime="text/plain")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "仅支持上传音频文件"


def test_voice_generic_mime_rejected_same_as_nestjs(monkeypatch):
    """octet-stream + .m4a 会被挡在 mime 闸门上（与 nestjs 的 multer filter 一致）

    detect_format 里那张「后缀兜底表」在当前链路上到不了 —— nestjs 的 audioFilter
    先按 audio/ 卡了一道。两层校验故意保持一致：要放开就得两边一起改，
    否则「同一份录音在直连和走网关时行为不同」这种鬼故事就该出现了。
    """
    use_recognizer(monkeypatch, asr_text="买菜 30元")

    resp = post_voice("u-ep-octet", filename="record.m4a", mime="application/octet-stream")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "仅支持上传音频文件"


# ---- 限流 ----


def test_rate_limit_11th_request_429(monkeypatch):
    use_vision(monkeypatch)

    codes = [post_image("u-ep-flood").status_code for _ in range(11)]

    assert codes[:10] == [200] * 10
    assert codes[10] == 429


def test_rate_limit_is_per_user(monkeypatch):
    """一个用户刷满不影响另一个用户（限流 key 用转发 user id）"""
    use_vision(monkeypatch)
    for _ in range(10):
        post_image("u-ep-full")

    assert post_image("u-ep-full").status_code == 429
    assert post_image("u-ep-other").status_code == 200
