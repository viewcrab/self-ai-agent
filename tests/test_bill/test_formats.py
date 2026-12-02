"""图片格式嗅探测试（纯函数，不联网）。

这一层的存在理由不是「拦掉非法文件」，而是**说对话**：DeepSeek 只认
JPEG/PNG/GIF/WebP，而 weiapp 会把 iOS 相册原图（HEIC）改名成 .jpg、
type 却留着 image/heic 上传。放行给模型的话，模型「看不见图」会回一个
空 rawText，用户收到的是「图片里没识别到文字，换一张更清晰的图试试」——
一张清晰得能数清头发的照片被判成不清晰，他会重拍，格式还是 HEIC。
"""
import pytest

from app.services.bill.formats import image_mime, sniff_image_format

JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 32
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
GIF87 = b"GIF87a" + b"\x00" * 32
GIF89 = b"GIF89a" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16
# HEIC（iPhone 相册原图）：ftyp 盒在偏移 4，品牌是 heic
HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 16


@pytest.mark.parametrize(
    "content,expected",
    [
        (JPEG, "jpeg"),
        (PNG, "png"),
        (GIF87, "gif"),
        (GIF89, "gif"),
        (WEBP, "webp"),
    ],
)
def test_sniff_known_formats(content, expected):
    assert sniff_image_format(content) == expected


@pytest.mark.parametrize("content", [b"", b"hello world", b"%PDF-1.7\n", b"BM" + b"\x00" * 30])
def test_sniff_rejects_non_image(content):
    assert sniff_image_format(content) is None


def test_sniff_rejects_heic_even_though_frontend_calls_it_jpg():
    """HEIC 原图必须被挡在这里（它是 400「不支持的图片格式」那条文案的唯一触发点）

    weiapp 的 downscaleToJpeg 有三条退回原图的路径，退回时上传的就是这个；
    文件名被强制写成 .jpg，mime 保留 image/heic —— 只有字节是真的。
    """
    assert sniff_image_format(HEIC) is None


def test_sniff_webp_requires_the_marker_at_offset_8():
    """WebP 的 WEBP 标记在偏移 8（0-3 是 RIFF、4-7 是文件长度），不能整串前缀比"""
    assert sniff_image_format(b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 16) is None
    # 太短的一串不能因为切片越界就崩
    assert sniff_image_format(b"RIFF\x24\x00") is None
    assert sniff_image_format(b"RIFF") is None


def test_sniff_does_not_guess_from_filename_or_mime():
    """签名只吃字节 —— 传进来的本来就只有字节，这条断言的是函数契约"""
    assert sniff_image_format(b"\x89PNG\r\n\x1a\n") == "png"
    assert sniff_image_format(b"GIF89a") == "gif"  # 只有魔数、没有图片体也算


def test_image_mime_maps_to_what_the_model_expects():
    """拼 data URL 用的 mime 必须来自嗅探结果（见 llm._data_url）"""
    assert image_mime("jpeg") == "image/jpeg"
    assert image_mime("png") == "image/png"
    assert image_mime("gif") == "image/gif"
    assert image_mime("webp") == "image/webp"
