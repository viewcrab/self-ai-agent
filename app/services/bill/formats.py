"""图片格式嗅探 —— 拍照识别只信字节，不信 content_type 与文件名。

【为什么必须嗅探】拍照识别改走 DeepSeek 看图后，图片不再经过腾讯云 OCR，
而 DeepSeek 只认 JPEG/PNG/GIF/WebP（按内容检测）。调用方传来的 mime 恰恰
是**唯一不能信**的东西：

  weiapp 的 downscaleToJpeg 有三条「退回原图」的路径（拿不到 canvas 上下文、
  toDataURL 抛 SecurityError、压完反而更大），退回时上传的是**相册原图**，
  而 iOS 相册原图是 HEIC。更难办的是 BillEditor 组文件时把文件名强制写成
  `.jpg`、type 却保留 `image/heic` —— 于是「按后缀猜」和「按 mime 猜」会
  得出两个互相矛盾的答案，只有 magic bytes 说的是真话。

【为什么要在调模型之前判】放行给模型不是「让上游报错」，而是**不可预测**：
模型很可能「看不见图」，回一个空 rawText，用户于是收到「图片里没识别到文字，
换一张更清晰的图试试」—— 一张清晰得能数清头发的照片被判成不清晰，
重试激励完全指错方向（用户会重拍，格式还是 HEIC）。所以这一层的价值不是
拦，是**说对话**。

同一个 sniff 结果也用来拼 data URL 的 mime（见 llm._data_url），
两处必须是同一个函数 —— 否则白名单放过了、服务端却按错的 mime 解码。
"""
from __future__ import annotations

# 魔数表：(格式名, 前缀字节)。GIF 有两个合法版本头。
_MAGIC: tuple[tuple[str, bytes], ...] = (
    ("jpeg", b"\xff\xd8\xff"),
    ("png", b"\x89PNG\r\n\x1a\n"),
    ("gif", b"GIF87a"),
    ("gif", b"GIF89a"),
)

# 格式名 → 发给模型时声明用的 mime
_MIME = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
}


def sniff_image_format(content: bytes) -> str | None:
    """按内容判图片格式；不认识（含 HEIC/BMP/PDF/半截文件）返回 None。

    WebP 要判 `RIFF????WEBP`：偏移 0 是 RIFF、偏移 8 才是 WEBP，
    中间 4 字节是文件长度，不能参与比较。
    """
    if not content:
        return None
    for name, magic in _MAGIC:
        if content.startswith(magic):
            return name
    if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "webp"
    return None


def image_mime(fmt: str) -> str:
    """格式名 → mime（只接受 sniff_image_format 的返回值）"""
    return _MIME[fmt]
