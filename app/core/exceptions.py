"""自定义异常 + FastAPI 异常处理器。

对应职责（对齐 nestjs）：
- InvalidInternalKeyError  → 401（内部密钥校验失败，防外部伪造用户头）
- UserDisabledError        → 403（权限判断：用户已被禁用）
- BillParseError           → 400（账单识别的入参问题：文件为空/格式不支持/没识别到文字）
- RecognitionNotConfiguredError → 503（没配腾讯云密钥 → **语音**记账不可用）
- BillVisionNotConfiguredError  → 503（没配 DeepSeek 密钥或关了拍照识别 → **图片**不可用）
- BillUpstreamError        → 502（识别上游调用失败，文案已翻译成用户能看懂的话）
- RagError                 → 400/404/413/500/503（RAG 文档与图片检索，自 learnai 合并；
  响应体保持 learnai 的 `{"error": ...}` 形状，而不是 `{"detail": ...}`）
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class AiError(Exception):
    """AI 服务异常基类。"""

    status_code: int = 500
    detail: str = "AI 服务内部错误"


class InvalidInternalKeyError(AiError):
    status_code = 401
    detail = "内部密钥无效"


class UserDisabledError(AiError):
    status_code = 403
    detail = "用户已被禁用，无法使用 AI 助手"


class BillParseError(AiError):
    """账单识别入参有问题（400）。detail 每次不同，由抛出方给。"""

    status_code = 400

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class RecognitionNotConfiguredError(AiError):
    """未配置腾讯云密钥：不影响服务启动，只让**语音**记账返回 503。

    文案刻意留着「腾讯云」三个字 —— 它现在只由语音链路抛出，
    照着这句话去查 TENCENT_SECRET_ID 是对的。拍照识别缺的是另一把密钥，
    见下一个类（两者共用一句话会让运维和客服都分不清是哪一个没配）。
    """

    status_code = 503
    detail = "识别服务未配置（缺少腾讯云密钥），请联系管理员"


class BillVisionNotConfiguredError(AiError):
    """未配置 DeepSeek 密钥（或 BILL_VISION_ENABLED=0）：**拍照识别**返回 503。

    为什么另起一个类而不是复用上面那句：拍照识别已经不走腾讯云了，
    让运维照着一句「缺少腾讯云密钥」去翻 TENCENT_SECRET_ID 会白花半小时。
    「或已停用」是给 BILL_VISION_ENABLED=0 留的 —— 那个开关也是这条文案。
    """

    status_code = 503
    detail = "拍照识别未配置（缺少 DeepSeek 密钥或已停用），请联系管理员"


class BillUpstreamError(AiError):
    """识别上游（腾讯云 / DeepSeek）调用失败（502）。

    detail 是翻译后的可读文案，绝不带密钥或原始响应体。
    """

    status_code = 502

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class RagError(AiError):
    """RAG 业务异常（自 learnai 合并）。

    状态码由抛出处决定（400 入参 / 404 图片不存在 / 413 文件过大 / 500 内部失败 /
    503 依赖未安装）。响应体沿用 learnai 的 `{"error": ...}` —— 教程里的前端
    （learnai/docs/image-vector-search-tutorial.md）按这个字段读取错误信息。
    """

    status_code = 400

    def __init__(self, detail: str, status_code: int = 400, extra: dict | None = None):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        # 附加字段（learnai 的部分错误响应带 id 等附加信息，如 {"error":..., "id":...}）
        self.extra = extra or {}


async def _ai_error_handler(request: Request, exc: AiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


async def _rag_error_handler(request: Request, exc: RagError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, content={"error": exc.detail, **exc.extra}
    )


def register_exception_handlers(app: FastAPI) -> None:
    """注册自定义异常的 HTTP 映射。

    注册基类即可覆盖全部子类（Starlette 会沿 MRO 找 handler）；
    上面两条具体类的注册留着不动，避免改到既有行为。
    """
    app.add_exception_handler(InvalidInternalKeyError, _ai_error_handler)
    app.add_exception_handler(UserDisabledError, _ai_error_handler)
    app.add_exception_handler(RagError, _rag_error_handler)
    app.add_exception_handler(AiError, _ai_error_handler)
