"""腾讯云 ASR 封装 —— 钱多多「记一笔」的语音记账。

（由 nestjs 的 tencent.service.ts 移植，行为以那份为准。）

拍照识别已经改走 DeepSeek 看图（见 llm.py），这里只剩语音一条链路 ——
所以本模块的 `OCR_IMAGE_MAX_BYTES` 那个名字有点名不副实：它现在描述的是
**上传期的体积闸门**（与 nestjs 的 multer / front-end 体验边界同步），
跟腾讯云或 OCR 都没关系了。值不要单方面改，nestjs 用同一个数挡上传。

【为什么密钥在这里】微应用前端会被构建成 zip、由 Flutter 宿主以 file:// 加载，
打进包里的任何密钥都等于公开（前端所有 VITE_ 变量都是明文）。所以 SecretId/SecretKey
只从 aiapi/.env 读，前端永远只调自家 /api/billings/ai/*。

【没配密钥时不 fail-fast】不像 AI_INTERNAL_KEY 那样卡启动：没开通腾讯云服务的机器
也得能把服务跑起来，所以缺密钥时只让**语音**记账 503 —— 报错落在「用户点识别」这一刻，
且文案是运维能直接照做的。拍照识别缺的是 DeepSeek 密钥，与这里无关。

【错误一律包一层】腾讯云的错误码（AuthFailure.SignatureFailure、
FailedOperation.ImageDecodeFailed…）对使用者没有意义，换成可读文案，并且
绝不回显 secretId / 原始响应体（日志只打 code 与异常类名）。

【SDK 是同步的】tencentcloud-sdk-python 内部用 requests，全部调用走
run_in_threadpool，别在 async 路由里阻塞事件循环。
"""
from __future__ import annotations

import base64
import secrets
from typing import Any

from fastapi.concurrency import run_in_threadpool
from tencentcloud.asr.v20190614 import asr_client, models as asr_models
from tencentcloud.common import credential as sdk_credential
from tencentcloud.common.profile.client_profile import ClientProfile
from tencentcloud.common.profile.http_profile import HttpProfile

from ... import config
from ...core.exceptions import BillParseError, BillUpstreamError, RecognitionNotConfiguredError
from ...core.logger import get_logger

logger = get_logger("aiapi.tencent")

# ---- 上限与常量（原 tencent.constants.ts，值不改）----

# 一句话识别支持的音频格式。
# ⚠️ 没有 webm —— 而 Chrome / Android WebView 的 MediaRecorder 只能产出
# `audio/webm;codecs=opus`（`audio/ogg` 会返回 false）。所以前端录音必须自己
# 编码成 16k 单声道 wav 送上来，不能把 MediaRecorder 的产物直接转发给腾讯云。
ASR_AUDIO_FORMATS = ("wav", "m4a", "mp3", "pcm", "ogg", "aac", "amr", "speex", "silk")

# 图片上传体积闸门（编码前的原始字节）：与 nestjs 的 multer limits 同一个数，
# 改动要两边同时 —— 那边才是前端会看到的文案，这里是直连时的兜底。
# 5MB 是保守值：weiapp 上传前会把长边压到 1600 并转 JPEG，实际远小于此。
OCR_IMAGE_MAX_BYTES = 5 * 1024 * 1024

# 音频原始字节上限：一句话识别 base64 后 ≤3MB → 编码前约 2.2MB。
# 按 16k / 16bit / 单声道 wav（32KB/s）换算约 60 秒，与前端的 55 秒掐点吻合。
ASR_AUDIO_MAX_BYTES = 2 * 1024 * 1024

# 一句话识别单次最长 60 秒（服务端兜底；前端按 55 秒掐）
ASR_MAX_SECONDS = 60

# SDK 请求超时（秒）：SDK 默认 60s，移动端等不起
TENCENT_REQ_TIMEOUT = 8

# mime → 一句话识别支持的格式。
# ⚠️ 没有 webm：Chrome / Android WebView 的 MediaRecorder 只产 webm/opus，
# 而腾讯云不收这个容器 —— 前端必须自己编码 16k wav（见 weiapp 的 audio.ts），
# 真收到 webm 就明确报错，不要静默失败。
MIME_FORMATS = {
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
    "audio/vnd.wave": "wav",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/amr": "amr",
}

# 后缀兜底（有些 WebView 上传时 mime 是 application/octet-stream）
EXT_FORMATS = {
    "wav": "wav",
    "m4a": "m4a",
    "mp3": "mp3",
    "aac": "aac",
    "ogg": "ogg",
    "amr": "amr",
    "pcm": "pcm",
}

_WEBM_MESSAGE = "当前环境录出的 webm 格式不被识别服务支持，请在 App 内使用语音记账"


def detect_format(content_type: str | None, filename: str | None) -> str:
    """录音格式判定：先认 mime，再认后缀。

    判不出来（含 webm）直接 BillParseError(400)，并告诉用户怎么办 ——
    这类失败在真机上只表现为「按钮没反应」，必须有话可说。
    """
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime in ("audio/webm", "video/webm"):
        raise BillParseError(_WEBM_MESSAGE)
    by_mime = MIME_FORMATS.get(mime)
    if by_mime:
        return by_mime

    ext = (filename or "").rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    if ext == "webm":
        raise BillParseError(_WEBM_MESSAGE)
    by_ext = EXT_FORMATS.get(ext)
    if by_ext:
        return by_ext

    raise BillParseError("不支持的音频格式，请上传 wav / m4a / mp3 录音")


# ---- 请求构造（测试接缝：monkeypatch 成 SimpleNamespace 后交给假 client 断言）----


def _build_asr_request(audio: bytes, audio_format: str, engine: str):
    """音频 → SentenceRecognitionRequest。

    DataLen 必须是 **base64 之前** 的字节数：SDK 用它做长度校验，传错会报参数错误。
    """
    req = asr_models.SentenceRecognitionRequest()
    req.ProjectId = 0  # 0 = 默认项目（类型是 Int64，传字符串会报参数错误）
    req.SubServiceType = 2  # 2 = 一句话识别（1 是实时流式，本场景用不到）
    req.EngSerViceType = engine
    req.SourceType = 1  # 1 = 直接传音频数据（0 是传 URL）
    req.VoiceFormat = audio_format
    req.UsrAudioKey = secrets.token_hex(10)
    req.Data = base64.b64encode(audio).decode("ascii")
    req.DataLen = len(audio)
    return req


def _wrap_error(err: Exception, scene: str) -> BillUpstreamError:
    """腾讯云 / 网络异常 → 可读的 502。

    按类给出可读文案，并把原始 code 附在括号里方便对照控制台。
    只打 code 与异常类名：message 里可能带请求细节，响应体更是整包数据。
    """
    code = getattr(err, "code", "") or ""
    logger.warning("[TENCENT] %s失败 code=%s type=%s", scene, code or "-", type(err).__name__)

    if code.startswith("AuthFailure") or code.startswith("Unauthorized"):
        return BillUpstreamError(f"{scene}服务鉴权失败（{code}），请检查腾讯云密钥配置")
    if code in ("RequestLimitExceeded", "LimitExceeded"):
        return BillUpstreamError(f"{scene}请求过于频繁，请稍后重试")
    suffix = f"（{code}）" if code else ""
    return BillUpstreamError(f"{scene}暂时不可用{suffix}，请稍后重试")


class Recognizer:
    """语音识别所需的 client。

    client 由外部注入：生产走 get_recognizer()（按凭据缓存），
    测试直接 `Recognizer(FakeAsr())` —— 不需要密钥、不联网。
    缺密钥时 client 是 None，调用时才 503（不影响服务启动）。

    （曾经这里是 (ocr, asr) 两个 client；拍照识别改走 DeepSeek 之后只剩 asr，
    所以 `ocr` 参数与 `recognize_text` 已删除 —— 见 llm.suggest_from_image。）
    """

    def __init__(
        self,
        asr: Any | None,
        *,
        asr_engine: str | None = None,
    ):
        self._asr = asr
        self._asr_engine = asr_engine or config.TENCENT_ASR_ENGINE

    @property
    def configured(self) -> bool:
        return self._asr is not None

    async def recognize_speech(self, audio: bytes, audio_format: str) -> str:
        """音频 → 文本（一句话识别，≤60 秒）"""
        client = self._require(self._asr)
        req = _build_asr_request(audio, audio_format, self._asr_engine)
        try:
            resp = await run_in_threadpool(client.SentenceRecognition, req)
        except Exception as err:  # noqa: BLE001
            raise _wrap_error(err, "语音识别") from None

        return (getattr(resp, "Result", None) or "").strip()

    def _require(self, client: Any | None):
        if client is None:
            raise RecognitionNotConfiguredError()
        return client


# 缓存键 = 凭据元组：配置变了（或测试 monkeypatch 了 config）自然重建 client
_cached: tuple[tuple[str, str, str], Recognizer] | None = None


def get_recognizer() -> Recognizer:
    """按当前配置取 Recognizer（凭据未变则复用已建的 client）。"""
    global _cached
    secret_id = config.TENCENT_SECRET_ID or ""
    secret_key = config.TENCENT_SECRET_KEY or ""
    region = config.TENCENT_REGION
    key = (secret_id, secret_key, region)
    if _cached is not None and _cached[0] == key:
        return _cached[1]

    if not secret_id or not secret_key:
        logger.warning(
            "[TENCENT] 未配置 TENCENT_SECRET_ID / TENCENT_SECRET_KEY —— "
            "记一笔的**语音**记账会返回 503（拍照识别走 DeepSeek，不受影响）"
        )
        recognizer = Recognizer(None)
    else:
        cred = sdk_credential.Credential(secret_id, secret_key)
        profile = ClientProfile()
        http_profile = HttpProfile()
        http_profile.reqTimeout = TENCENT_REQ_TIMEOUT
        profile.httpProfile = http_profile
        logger.info(
            "[TENCENT] 语音识别已就绪 region=%s asr=%s",
            region,
            config.TENCENT_ASR_ENGINE,
        )
        recognizer = Recognizer(asr_client.AsrClient(cred, region, profile))

    _cached = (key, recognizer)
    return recognizer
