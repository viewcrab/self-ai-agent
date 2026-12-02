"""账单识别编排 —— 把「一张图 / 一段录音」变成「记一笔」表单字段。

两条链路只有第一步不同，之后共用同一套合并与收尾：
  图片 → llm.suggest_from_image（DeepSeek 看图，**主解析器**）→ 规则补空 + 算日期
  录音 → Recognizer.recognize_speech（腾讯云 ASR）→ 规则解析 → llm 抽字段

规则解析器（parser.py）仍然在位，但角色变了：从「主解析器」退成「校验支点 + 补空」——
日期一律由它算（模型给的日期不用）、分类要能在用户分类表里对上、模型整个不可用时
语音链路仍由它给出完整结果。想看解析逻辑就单测 parser，这里只做 IO 编排与合并。

识别**不落库**：账单是用户点保存才建的，这里既不存原图也不存录音 ——
用户的票据照片没必要留在服务器上。日志同理：模型输出里的票据正文一律不进日志。
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from ...core.exceptions import (
    BillParseError,
    BillUpstreamError,
    BillVisionNotConfiguredError,
)
from ...core.logger import get_logger
from . import formats, llm
from ...api.schemas import CategoryRef
from .parser import CategoryRef as ParserCategoryRef
from .parser import ParsedBill, parse_bill_text
from .tencent import (
    ASR_AUDIO_MAX_BYTES,
    OCR_IMAGE_MAX_BYTES,
    Recognizer,
    detect_format,
    get_recognizer,
)

logger = get_logger("aiapi.bill_service")


async def parse_image(
    content: bytes,
    *,
    content_type: str | None,
    categories: list[CategoryRef],
    user_id: str,
    now_ts: int | None = None,
) -> dict:
    """图片 → 预填字段（对应 nestjs 的 BillingAiService.parseImage）

    与语音链路最大的不同：这里**没有规则兜底**。模型是主解析器，它不可用时
    只能如实报错（503/502），不能退化成「返回一个什么都没识别出来的 200」——
    那种响应会让前端显示「已识别」，而用户什么都没拿到。
    """
    image_format = _check_image(content, content_type)
    if not llm.vision_llm_available():
        raise BillVisionNotConfiguredError()

    # mime 用嗅探结果，不用 content_type：相册原图（HEIC）会被前端改名成 .jpg 上传，
    # 请求头说的和字节说的不是一回事，而服务端只认字节
    suggestion = await llm.suggest_from_image(
        content, formats.image_mime(image_format), categories
    )
    if suggestion is None:
        raise BillUpstreamError("图片识别暂时不可用，请稍后重试")

    text = (suggestion.raw_text or "").strip()
    if not text:
        # 模型看过了、说图里没有可读文字 —— 与「模型挂了」是两件事，
        # 重试没用，该让用户换一张（文案沿用旧版，用户心智不变）
        raise BillParseError("图片里没识别到文字，换一张更清晰的图试试")

    return await _to_vo_from_model(suggestion, text, categories, user_id, now_ts)


async def parse_voice(
    content: bytes,
    *,
    content_type: str | None,
    filename: str | None,
    categories: list[CategoryRef],
    user_id: str,
    now_ts: int | None = None,
    recognizer: Recognizer | None = None,
) -> dict:
    """录音 → 预填字段（对应 nestjs 的 BillingAiService.parseVoice）"""
    _check_audio(content, content_type)
    audio_format = detect_format(content_type, filename)
    rec = recognizer or get_recognizer()
    text = await rec.recognize_speech(content, audio_format)
    if not text.strip():
        raise BillParseError("没听清，请靠近麦克风再说一次")
    return await _to_vo_from_text(text, categories, user_id, now_ts)


# ---- 入参校验（文案照抄 nestjs 侧；weiapp 的 toast 直接展示这句话）----


def _check_image(content: bytes, content_type: str | None) -> str:
    """图片入参校验 → 返回嗅探到的真实格式（供拼 data URL 用）

    校验顺序是 **空 → mime → 体积 → 嗅探**，刻意如此：体积那条用的假数据
    （5MB+1 个 'x' 冒充 image/png）只有在嗅探之前才判得到，否则一条正常的
    「图片太大」会变成「格式不支持」，两句文案指向的修法完全不同。
    """
    if not content:
        raise BillParseError("请上传图片文件")
    mime = (content_type or "").split(";")[0].strip().lower()
    if not mime.startswith("image/"):
        raise BillParseError("仅支持上传图片文件")
    if len(content) > OCR_IMAGE_MAX_BYTES:
        # nestjs 的 multer 会先按同样上限挡掉（那才是前端会看到的文案），
        # 这条只在绕过 nestjs 直连时出现
        raise BillParseError("图片太大了，请上传 5MB 以内的图片")

    image_format = formats.sniff_image_format(content)
    if image_format is None:
        # 必须是 400 而不是让模型去处理：模型「看不见」HEIC 时会回一个空 rawText，
        # 用户于是收到「图片里没识别到文字，换一张更清晰的图试试」—— 一张清晰的
        # 照片被判成不清晰，他会重拍，而格式还是 HEIC
        raise BillParseError("不支持的图片格式，请上传 JPG / PNG 图片或重新截图")
    return image_format


def _check_audio(content: bytes, content_type: str | None) -> None:
    if not content:
        raise BillParseError("请上传音频文件")
    mime = (content_type or "").split(";")[0].strip().lower()
    if not (mime.startswith("audio/") or mime == "video/webm"):
        raise BillParseError("仅支持上传音频文件")
    if len(content) > ASR_AUDIO_MAX_BYTES:
        raise BillParseError("录音太长了，请控制在 60 秒以内")


# ---- 解析 → 抽字段 → 合并 → 收尾 ----


def _should_try_llm(text: str) -> bool:
    """语音链路要不要调模型。

    只剩一道「这像不像记账」的闸门：不像的转写（「今天天气不错」）模型也找不出金额，
    白花一次调用和一两秒延迟。**它不再是省钱开关** —— 只要转写里有数字/钱/收支词，
    不管规则拿没拿全都要过模型（模型是主解析器，不是兜底）。
    真正的成本回滚开关是 `BILL_LLM_FALLBACK=0`（退回纯规则）。

    顺带一提，不带钱单位的转写（「昨天买菜三十五」）规则确实认不出金额 ——
    归一化那步会把数词换成 35，但没有标签/单位/小数点的裸整数不作数。
    """
    return llm.text_llm_available() and llm.looks_like_bill_text(text)


def _merge_fields(rule: ParsedBill, suggestion: llm.LlmSuggestion | None) -> dict:
    """合并规则与模型的字段：**模型优先、规则补空**，方向另算（见 _pick_direction）。

    为什么模型优先：看图链路里它看得见版面（小票上「单价 30 / 实付 128.5」两行，
    模型会挑对合计，规则只会按候选优先级挑最大的）；语音链路同理，规则认不出的
    写法本来就该由模型说了算。规则补空保证「模型没给的部分不会比从前差」。
    """
    amount = suggestion.amount if suggestion and suggestion.amount is not None else rule.amount

    if (
        suggestion
        and suggestion.amount is not None
        and rule.amount is not None
        and abs(suggestion.amount - rule.amount) > 0.005
    ):
        # 分歧不总是模型错（见上面的例子），所以两个值都留着、也都进日志：
        # 不因此丢字段，也不加用户看不见的 warning（warnings 前端并不展示，见 docs）
        logger.warning(
            "[BILL-MERGE] amount-disagree model=%s rule=%s", suggestion.amount, rule.amount
        )

    return {
        "amount": amount,
        "category_id": (suggestion.category_id if suggestion else None) or rule.category_id,
        "category_name": (suggestion.category_name if suggestion else None) or rule.category_name,
        "type": _pick_direction(rule, suggestion),
        "desc": (suggestion.desc if suggestion else None) or rule.desc,
    }


def _pick_direction(rule: ParsedBill, suggestion: llm.LlmSuggestion | None) -> str:
    """收支方向：三分法，唯一不跟着「模型优先」走的字段。

    方向判反**错了不像错**：金额、分类、时间全都正常，只有余额反了，用户多半发现不了。
    所以规则在它有文本依据时（只命中一侧方向词）不让步 —— 挡住「小票上印着
    『退款说明：7 天无理由』，模型判成 INPUT」这类由版面上下文引发的符号翻转；
    规则自己承认在猜的时候（两侧词都命中 = 冲突，或两侧都没命中 = App 默认值）
    才听模型的。
    """
    model_type = suggestion.type if suggestion else None
    if model_type is None:
        return rule.type
    if rule.direction_evidenced and not rule.direction_conflict:
        return rule.type
    return model_type


def _llm_contributed(rule: ParsedBill, suggestion: llm.LlmSuggestion | None, fields: dict) -> bool:
    """语音链路的 engine：模型是否真的改动了最终结果（只看结果，不看它说了什么）"""
    if suggestion is None:
        return False
    return (
        fields["amount"] != rule.amount
        or fields["category_id"] != rule.category_id
        or fields["type"] != rule.type
        or fields["desc"] != rule.desc
    )


def _finish_vo(
    *,
    source: Literal["ocr", "asr"],
    fields: dict,
    billing_time: int,
    engine: Literal["rule", "llm"],
    user_id: str,
) -> dict:
    """把字段组装成 VO。

    这是 `amount` 缺省语义的**唯一住所**（「没识别到就整个键省略，不是 null 不是 0」）——
    两条链路都从这里出去，别在别处再写一遍组 dict 的代码，那个坑踩一次就够了。
    """
    amount = fields["amount"]
    category_id = fields["category_id"]

    # warnings 按最终结果重算，而不是在规则的 warnings 上剪枝：
    # 否则「已补上金额」还会挂着「没识别出金额，请手动填写」
    warnings: list[str] = []
    if amount is None:
        warnings.append("没识别出金额，请手动填写")
    if category_id is None:
        warnings.append("没能匹配到分类，请自行选择")

    # 合并后重算：金额与分类都落地才算 high
    confidence = "high" if amount is not None and category_id else "low"

    logger.info(
        "[BILL-AI] source=%s user=%s amount=%s category=%s confidence=%s engine=%s",
        source,
        user_id,
        amount if amount is not None else "-",
        fields["category_name"] or "-",
        confidence,
        engine,
    )

    vo: dict = {
        "type": fields["type"],
        "billingTime": billing_time,
        "categoryId": category_id,
        "categoryName": fields["category_name"],
        "desc": fields["desc"],
        "source": source,
        "confidence": confidence,
        "warnings": warnings,
        "rawText": fields["raw_text"],
        "engine": engine,
    }
    # 金额没识别到就**不带这个键**（不是 null/0）：前端据此保留用户已输入的值
    if amount is not None:
        vo["amount"] = amount
    return vo


async def _to_vo_from_model(
    suggestion: llm.LlmSuggestion,
    text: str,
    categories: list[CategoryRef],
    user_id: str,
    now_ts: int | None,
) -> dict:
    """看图链路的收尾：模型给字段，规则给日期与分类背书。"""
    refs = [ParserCategoryRef(id=c.id, name=c.name) for c in categories]
    # 用调用方的时钟：相对日期与兜底时间都以它为准（见 dto.parse_now 的注释）
    now = datetime.fromtimestamp(now_ts) if now_ts is not None else datetime.now()

    fields = _merge_fields(parse_bill_text(text, refs, now), suggestion)
    fields["raw_text"] = text

    billing_time = _pick_billing_time(suggestion, text, refs, now)
    # 看图链路没有「没用模型」的成功路径（每张图都必须过模型、且这里就是从模型结果
    # 出去的），所以 engine 恒为 llm —— 恒定的值才是诚实的统计口径
    return _finish_vo(
        source="ocr", fields=fields, billing_time=billing_time, engine="llm", user_id=user_id
    )


def _pick_billing_time(
    suggestion: llm.LlmSuggestion,
    text: str,
    refs: list[ParserCategoryRef],
    now: datetime,
) -> int:
    """日期：模型照抄的时间行优先，其次从整页原文里找，最后今天的兜底。

    为什么要单独用 dateText 试一次：模型是**选择性**转写 rawText 的，它可能只写
    「永辉超市 ¥128.50」而略掉时间戳，规则于是一路掉到第四级兜底 ——
    把三天前的小票记成今天，而且同样「错了不像错」。
    """
    fallback = int(now.timestamp())
    if suggestion.date_text:
        dated = parse_bill_text(suggestion.date_text, refs, now).billing_time
        if dated != fallback:
            # 只有真的解析出日期才采用：等于 fallback 说明这一行里没有日期
            # （或写的是「今天」），那就不该覆盖规则从整页原文里找到的结果
            return dated
    return parse_bill_text(text, refs, now).billing_time


async def _to_vo_from_text(
    text: str,
    categories: list[CategoryRef],
    user_id: str,
    now_ts: int | None,
) -> dict:
    """语音链路的收尾：ASR 文本 → 规则先跑 → 模型抽字段 → 合并"""
    refs = [ParserCategoryRef(id=c.id, name=c.name) for c in categories]
    now = datetime.fromtimestamp(now_ts) if now_ts is not None else datetime.now()

    rule = parse_bill_text(text, refs, now)

    suggestion = None
    if _should_try_llm(text):
        suggestion = await llm.suggest_bill_fields(text, categories)

    fields = _merge_fields(rule, suggestion)
    fields["raw_text"] = text  # 语音的 rawText 就是 ASR 转写，逐字回给前端
    engine: Literal["rule", "llm"] = "llm" if _llm_contributed(rule, suggestion, fields) else "rule"
    # 日期永远走规则那条线（4 个用例撑着，且总有兜底值）—— 模型给的日期一律不用，
    # 连它的 dateText 也不看（那是给看图链路补「模型漏抄了时间戳」用的）
    return _finish_vo(
        source="asr",
        fields=fields,
        billing_time=rule.billing_time,
        engine=engine,
        user_id=user_id,
    )
