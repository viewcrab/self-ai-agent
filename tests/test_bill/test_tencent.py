"""腾讯云 ASR 封装测试（全程假 client，不联网、不需要真实密钥）。

（OCR 那一半已经随拍照识别改走 DeepSeek 一起删掉了 —— 图片格式白名单现在
由 formats.py 管，见 test_formats.py。）

盯的是三件事：
 1. 请求字段与 nestjs 那份逐个一致（尤以 DataLen = base64 之前的字节数最易错）；
 2. 错误码 → 可读文案的映射逐字一致，且**不泄露密钥 / 原始响应体**；
 3. 没配密钥时是 503（功能不可用）而不是启动失败。
"""
import asyncio
import base64
from types import SimpleNamespace

import pytest
from tencentcloud.common.exception.tencent_cloud_sdk_exception import (
    TencentCloudSDKException,
)

from app import config
from app.core.exceptions import BillParseError, BillUpstreamError, RecognitionNotConfiguredError
from app.services.bill import tencent
from app.services.bill.tencent import Recognizer, detect_format, get_recognizer

SECRET_ID = "AKIDfakefakefakefakefakefake"
SECRET_KEY = "fakekeyfakekeyfakekeyfakekey"


class FakeAsrClient:
    def __init__(self, result="", error=None):
        self.calls = []
        self._result = result
        self._error = error

    def SentenceRecognition(self, req):
        self.calls.append(req)
        if self._error is not None:
            raise self._error
        return SimpleNamespace(Result=self._result)


@pytest.fixture(autouse=True)
def _reset_recognizer_cache():
    """get_recognizer 有进程级缓存，用例之间必须隔离。"""
    tencent._cached = None
    yield
    tencent._cached = None


def run(coro):
    return asyncio.run(coro)


# ---- ASR ----


def report(audio: bytes, format: str = "wav", engine: str = "16k_zh") -> dict:
    """用真请求对象跑一遍并取出实际会被序列化上传的字段"""
    req = tencent._build_asr_request(audio, format, engine)
    return req._serialize()


def test_asr_request_fields_match_nestjs():
    """字段逐条对齐 tencent.service.ts（ProjectId/SubServiceType/SourceType 都是数字）"""
    audio = b"\x00" * 3000
    payload = report(audio, "wav")

    assert payload["ProjectId"] == 0
    assert payload["SubServiceType"] == 2
    assert payload["SourceType"] == 1
    assert payload["EngSerViceType"] == "16k_zh"
    assert payload["VoiceFormat"] == "wav"
    assert payload["UsrAudioKey"]


def test_asr_datalen_is_bytes_before_base64():
    """DataLen 必须是 base64 **之前** 的字节数：传成 base64 长度会被 SDK 判参数错"""
    audio = b"\x01" * 1536
    payload = report(audio)

    assert payload["DataLen"] == 1536
    assert len(payload["Data"]) > payload["DataLen"]  # base64 膨胀了
    assert base64.b64decode(payload["Data"]) == audio


def test_asr_voice_format_and_engine_follow_config():
    """VoiceFormat 用检测结果，引擎用配置（可换方言/英文）"""
    payload = report(b"\x00" * 10, "m4a", "16k_en")
    assert payload["VoiceFormat"] == "m4a"
    assert payload["EngSerViceType"] == "16k_en"


def test_asr_result_is_stripped():
    asr = FakeAsrClient(result="  昨天买菜三十五块\n")
    rec = Recognizer(asr)

    assert run(rec.recognize_speech(b"\x00" * 100, "wav")) == "昨天买菜三十五块"


def test_asr_usr_audio_key_is_unique_per_call():
    """UsrAudioKey 是追踪用的唯一键，两次调用不能撞"""
    keys = {report(b"\x00" * 10)["UsrAudioKey"] for _ in range(20)}
    assert len(keys) == 20


def test_asr_happy_path_passes_real_request_object():
    """真 client 收到的是真 SentenceRecognitionRequest（不是 dict）"""
    asr = FakeAsrClient(result="买了杯咖啡 25 元")
    rec = Recognizer(asr)

    run(rec.recognize_speech(b"\x00" * 2048, "wav"))

    req = asr.calls[0]
    assert req.DataLen == 2048
    assert req.VoiceFormat == "wav"


# ---- 错误映射 ----


def test_missing_credential_is_503():
    """没配密钥：client 是 None，调用时 503，文案指向腾讯云（这条链路确实缺它）"""
    rec = Recognizer(None)
    assert rec.configured is False

    with pytest.raises(RecognitionNotConfiguredError) as exc:
        run(rec.recognize_speech(b"\x00" * 10, "wav"))
    assert exc.value.status_code == 503
    assert exc.value.detail == "识别服务未配置（缺少腾讯云密钥），请联系管理员"


def test_get_recognizer_without_keys_does_not_construct_client(monkeypatch):
    """缺密钥时不该去建 client（SDK 建 client 本身不联网，但没意义）"""
    monkeypatch.setattr(config, "TENCENT_SECRET_ID", "")
    monkeypatch.setattr(config, "TENCENT_SECRET_KEY", "")

    rec = get_recognizer()
    assert rec.configured is False


def test_get_recognizer_caches_by_credential(monkeypatch):
    """凭据没变就复用已建的 client；凭据一变就重建"""
    monkeypatch.setattr(config, "TENCENT_SECRET_ID", SECRET_ID)
    monkeypatch.setattr(config, "TENCENT_SECRET_KEY", SECRET_KEY)

    first = get_recognizer()
    assert first.configured is True
    assert get_recognizer() is first

    monkeypatch.setattr(config, "TENCENT_SECRET_KEY", SECRET_KEY + "-rotated")
    assert get_recognizer() is not first


def test_error_is_502_with_readable_message():
    err = TencentCloudSDKException("FailedOperation.SilenceDetected", "no speech")
    rec = Recognizer(FakeAsrClient(error=err))

    with pytest.raises(BillUpstreamError) as exc:
        run(rec.recognize_speech(b"\x00" * 10, "wav"))

    assert exc.value.status_code == 502
    assert exc.value.detail == "语音识别暂时不可用（FailedOperation.SilenceDetected），请稍后重试"


def test_auth_failure_is_502_and_points_at_config():
    """鉴权失败要指向「检查密钥配置」而不是让用户重试"""
    err = TencentCloudSDKException("AuthFailure.SignatureFailure", "signature mismatch")
    rec = Recognizer(FakeAsrClient(error=err))

    with pytest.raises(BillUpstreamError) as exc:
        run(rec.recognize_speech(b"\x00" * 10, "wav"))
    assert exc.value.detail == "语音识别服务鉴权失败（AuthFailure.SignatureFailure），请检查腾讯云密钥配置"

    unauthorized = TencentCloudSDKException("UnauthorizedOperation", "no permission")
    rec2 = Recognizer(FakeAsrClient(error=unauthorized))
    with pytest.raises(BillUpstreamError) as exc2:
        run(rec2.recognize_speech(b"\x00" * 10, "wav"))
    assert "语音识别服务鉴权失败" in exc2.value.detail


def test_rate_limited_is_502_with_retry_hint():
    for code in ("RequestLimitExceeded", "LimitExceeded"):
        rec = Recognizer(FakeAsrClient(error=TencentCloudSDKException(code, "too many")))
        with pytest.raises(BillUpstreamError) as exc:
            run(rec.recognize_speech(b"\x00" * 10, "wav"))
        assert exc.value.detail == "语音识别请求过于频繁，请稍后重试"


def test_network_error_without_code_still_readable():
    """网络层异常没有 code，也不能把异常原文抛给用户"""
    rec = Recognizer(FakeAsrClient(error=ConnectionError("https://asr.tencentcloudapi.com refused")))

    with pytest.raises(BillUpstreamError) as exc:
        run(rec.recognize_speech(b"\x00" * 10, "wav"))

    assert exc.value.detail == "语音识别暂时不可用，请稍后重试"
    assert "asr.tencentcloudapi.com" not in exc.value.detail


def test_error_detail_never_leaks_credentials():
    """密钥可能出现在某些异常的 message 里 —— 文案与日志都不能带出去"""
    leaky = TencentCloudSDKException(
        "AuthFailure.SignatureFailure",
        f"credential={SECRET_ID}/{SECRET_KEY} signature invalid",
    )
    rec = Recognizer(FakeAsrClient(error=leaky))

    with pytest.raises(BillUpstreamError) as exc:
        run(rec.recognize_speech(b"\x00" * 10, "wav"))

    assert SECRET_KEY not in exc.value.detail
    assert SECRET_KEY not in str(exc.value)
    assert SECRET_ID not in exc.value.detail


# ---- 录音格式判定 ----


@pytest.mark.parametrize(
    "mime,expected",
    [
        ("audio/wav", "wav"),
        ("audio/wave", "wav"),
        ("audio/x-wav", "wav"),
        ("audio/mp4", "m4a"),
        ("audio/x-m4a", "m4a"),
        ("audio/mpeg", "mp3"),
        ("audio/aac", "aac"),
        ("audio/ogg", "ogg"),
        ("audio/amr", "amr"),
    ],
)
def test_detect_format_by_mime(mime, expected):
    assert detect_format(mime, "record.wav") == expected


def test_detect_format_tolerates_mime_parameters_and_case():
    """WebView 会送 `audio/wav;codecs=1` 这类带参数的 mime"""
    assert detect_format("Audio/WAV; codecs=1", "x") == "wav"


def test_detect_format_webm_explicitly_rejected():
    """webm 必须明确报错：Chrome/WebView 的 MediaRecorder 只产这个，腾讯云不收"""
    for meta in [("audio/webm;codecs=opus", "record.webm"), ("video/webm", "x")]:
        with pytest.raises(BillParseError) as exc:
            detect_format(*meta)
        assert exc.value.detail == (
            "当前环境录出的 webm 格式不被识别服务支持，请在 App 内使用语音记账"
        )


def test_detect_format_falls_back_to_extension():
    """mime 是 octet-stream 时靠后缀兜底"""
    assert detect_format("application/octet-stream", "record.mp3") == "mp3"
    assert detect_format("", "RECORD.PCM") == "pcm"


def test_detect_format_webm_extension_rejected():
    with pytest.raises(BillParseError) as exc:
        detect_format("application/octet-stream", "record.webm")
    assert "webm 格式不被识别服务支持" in exc.value.detail


def test_detect_format_unknown_is_400():
    with pytest.raises(BillParseError) as exc:
        detect_format("text/plain", "readme.txt")
    assert exc.value.detail == "不支持的音频格式，请上传 wav / m4a / mp3 录音"
    assert exc.value.status_code == 400
