r"""识别文本 → 账单字段（纯函数，图片转写与语音转写共用）。

（由 nestjs 的 bill-text-parser.ts 逐条移植，行为以那份的 23 个单测为准。）

输入是「一段文字」：可能是拍照识别给出的整页转写文本，也可能是
「昨天买菜三十五」这样的语音转写。输出直接对应「记一笔」表单的字段，
前端拿去做预填，用户核对后自己点保存 —— 所以这里**宁可少填也不要填错**：
拿不准的字段留空并给 warnings，绝不猜一个看起来合理的值。

三条硬规矩：
 1. 只认阿拉伯数字与「三十五块」这类中文数词，不猜没有金额的文本；
 2. 分类必须能在**用户自己的分类表**里找到对应名字才返回，否则留空；
 3. 所有解析都在归一化后的副本上做，原文由调用方（service）原样带回去给前端。

移植时的坑（JS → Python），都已在代码里对应处理：
 - JS 的 `\d` 只认 ASCII，Python 的是 Unicode（`\d` 能匹配「٣」）→ 所有正则显式写 `[0-9]`。
   注意**不能**用 re.ASCII 图省事：那会把 `\s` 也收窄，而 JS 的 `\s` 认全角空格 U+3000。
 - 全角数字用 `chr(ord(c) - 0xFEE0)`，不是 `str(码位)`（第一版 JS 就栽在这里）。
 - `Math.round` 是四舍五入，Python 的 `round()` 是银行家舍入 → 自己写 `_round_half_up`。
 - JS 的 `Number(undefined)` 是 NaN 不炸，Python 会抛 → `_to_amount` 全程兜住。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .keywords import (
    AMOUNT_LABELS,
    CATEGORY_KEYWORDS,
    DATE_LABELS,
    INCOME_WORDS,
    MERCHANT_LABELS,
    OUTPUT_WORDS,
)

# 金额上限：超过这个数就不像一笔日常消费了（订单号那种长数字串也靠它挡）
_MAX_AMOUNT = 1_000_000


@dataclass
class CategoryRef:
    """用户可用分类（系统公共 ∪ 本人私有），由调用方从仓储取好传进来"""

    id: str
    name: str


@dataclass
class ParsedBill:
    type: str  # 'INPUT' | 'OUTPUT'
    billing_time: int  # 秒级时间戳
    category_id: str | None
    category_name: str | None
    desc: str
    confidence: str  # high = 金额与分类都比较确定；low = 有字段落空
    warnings: list[str]
    amount: float | None = None  # 没识别出金额时为 None（前端提示手填）
    # 收入词与支出强信号同时命中 —— 规则一律按「支出」算，但这是唯一需要外部仲裁的
    # 分歧点：判反会静默把余额反过来。留给 service 决定要不要叫 LLM（不进 VO）。
    direction_conflict: bool = False
    # 方向**有文本依据**（收入词与支出词只命中了一侧）。与上面那条一起把方向分成三态：
    # 有依据 / 冲突 / 纯默认值，service 按这三态决定听谁的（见 service._pick_direction）。
    direction_evidenced: bool = False


# 金额候选：priority 越小越可信（0=带标签，1=块毛分，2=¥，3=元/块，4=裸小数兜底）
AmountCandidate = tuple[float, int]


# ---- 正则（一律 ASCII 数字，见模块注释）----

# 中文数词（含「两」和「〇」）
_CN_NUM_CHARS = "零〇一二两三四五六七八九十百千万亿点"
_CN_RUN_RE = re.compile(f"[{_CN_NUM_CHARS}]+")
# 数词后紧跟的钱单位（决定「三十五」要不要转成 35）
_CN_MONEY_AFTER_RE = re.compile(r"^\s*(?:元|块|毛|角|分|钱|人民币|¥|￥)")
# 数词前是花钱动作（覆盖「买菜三十五」这种不带单位的说法）
_CN_MONEY_BEFORE_RE = re.compile(r"[花付收买充赚领交借支销赏]$")

# 金额扫描。
# 前后瞻把「12:30」「2026-09-20」「订单号 2026092012345678」这类数字排除掉：
# 起始位置前面不能是数字/小数点/连字符/斜杠，结束位置后面也不能是同类字符。
# （『:』只放在后瞻里——标签后面常直接跟冒号，放前面会把「金额:128」挡掉。）
_MONEY_RE = re.compile(
    r"(?<![0-9.,\-/])([¥￥]?\s*)([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.([0-9]{1,2}))?(?:\s*(元|块))?(?![0-9.,\-/:])"
)


def _round_half_up(value: float) -> float:
    """四舍五入到分（对齐 JS 的 Math.round；Python 的 round() 是银行家舍入）"""
    return math.floor(value * 100 + 0.5) / 100


def _js_number_str(value: int | float) -> str:
    """数字转字符串（对齐 JS 的 String(n)：35.0 要写成 "35" 而不是 "35.0"）"""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _parse_cn_number(run: str) -> int | float | None:
    """中文数词 → 数字；不合法（如「十八十」）返回 None，由调用方保留原文"""
    if "点" in run:
        parts = run.split("点")
        int_part = parts[0]
        dec_part = parts[1] if len(parts) > 1 else ""
        int_val = _parse_cn_number(int_part) if int_part else 0
        if int_val is None:
            return None
        dec_chars = "零〇一二三四五六七八九"
        digits = [i for i in (dec_chars.find(c) for c in dec_part) if i >= 0]
        if not digits:
            return int_val
        return int_val + float("0." + "".join(str(d) for d in digits))

    digits_map = {
        "零": 0, "〇": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4,
        "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    }
    units_map = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}

    total = 0
    section = 0
    current = 0
    saw_any = False

    for ch in run:
        if ch in digits_map:
            current = digits_map[ch]
            saw_any = True
            continue
        unit = units_map.get(ch)
        if not unit:
            return None
        saw_any = True
        if unit >= 10000:
            section = (section + current) * unit
            total += section
            section = 0
        else:
            # 「十五」= 15（十前面没有数字时按 1 算）
            section += (1 if current == 0 else current) * unit
        current = 0

    if not saw_any:
        return None
    return total + section + current


def normalize_text(text: str) -> str:
    """文本归一化（在副本上做，rawText 仍返回原文）：
     - 全角数字/小数点/￥ → 半角（OCR 经常吐全角）
     - 「三十五块」这类中文数词 → 阿拉伯数字，但**只在钱语境里**转：
       后面跟钱单位，或前面是花钱动作。否则「一共两个人」会被改成「1共2个人」。
    """
    # 全角数字：chr(ord(c) - 0xFEE0) 不能写成 str(...) —— 那会得到十进制码位，
    # 「１２８」会变成「495056」
    out = re.sub(r"[０-９]", lambda m: chr(ord(m.group(0)) - 0xFEE0), text)
    out = re.sub(r"[．。]", ".", out)
    out = out.replace("￥", "¥").replace("：", ":")
    return _CN_RUN_RE.sub(lambda m: _replace_cn_run(out, m), out)


def _replace_cn_run(src: str, m: re.Match) -> str:
    """钱语境里的中文数词替换（before/after 取自替换前的 src，与 JS 版一致）"""
    run = m.group(0)
    before = src[max(0, m.start() - 4):m.start()]
    after = src[m.end():]
    in_money_context = bool(
        _CN_MONEY_AFTER_RE.search(after) or _CN_MONEY_BEFORE_RE.search(before)
    )
    if not in_money_context:
        return run
    value = _parse_cn_number(run)
    return run if value is None else _js_number_str(value)


def cn_number_values(text: str | None) -> list[float]:
    """文本里所有中文数词解析出的数值。

    给 LLM 结果校验用（把「八千」核对回 8000）——规则线自己不需要，
    它是在归一化副本上一次性把数词换成阿拉伯数字的。
    """
    values: list[float] = []
    for m in _CN_RUN_RE.finditer(text or ""):
        value = _parse_cn_number(m.group(0))
        if value is not None:
            values.append(float(value))
    return values


def _to_amount(int_part: str, dec_part: str | None) -> float | None:
    """把一个金额串（可能带千分位）转成数字；不合法返回 None（对齐 JS 的 NaN）"""
    try:
        int_val = int(int_part.replace(",", ""))
    except (TypeError, ValueError):
        return None
    dec_val = 0.0
    if dec_part:
        try:
            dec_val = float("0." + dec_part)
        except (TypeError, ValueError):
            return None
    return _round_half_up(int_val + dec_val)


def _is_plausible_amount(value: float | None) -> bool:
    """金额合理性：正数且不超过上限（排除订单号那种长数字串）"""
    return value is not None and 0 < value < _MAX_AMOUNT


def _scan_amounts(text: str) -> list[AmountCandidate]:
    """扫描所有金额候选。

    priority: 0 带标签 / 1 「X块Y毛」/ 2 带 ¥ / 3 带元块 / 4 裸小数
    """
    candidates: list[AmountCandidate] = []

    # 0) 带标签：按 AMOUNT_LABELS 的顺序（顺序即优先级，见 keywords.py）
    for label in AMOUNT_LABELS:
        idx = text.find(label)
        if idx < 0:
            continue
        window = text[idx + len(label): idx + len(label) + 20]
        m = _MONEY_RE.search(window)
        if not m:
            continue
        value = _to_amount(m.group(2), m.group(3))
        if _is_plausible_amount(value):
            candidates.append((value, 0))
        break  # 顺序即优先级：命中一个标签就不再往后找

    # 1) 「35块5毛」「35块5」——复合金额，低位毛/角/分要并进小数
    # 前置 lookbehind 挡掉「0.5块」里的「5块」：那是一个小数，不是「5块」
    composite = re.search(
        r"(?<![0-9.])([0-9]+)\s*块\s*([0-9]+)?\s*(?:毛|角)?\s*([0-9]+)?\s*分?", text
    )
    if composite:
        yuan = int(composite.group(1))
        jiao = int(composite.group(2)) if composite.group(2) else 0
        fen = int(composite.group(3)) if composite.group(3) else 0
        value = _round_half_up(yuan + jiao / 10 + fen / 100)
        if _is_plausible_amount(value):
            candidates.append((value, 1))

    # 2) 带 ¥ 前缀 / 3) 带元、块后缀 / 4) 裸小数兜底
    for m in _MONEY_RE.finditer(text):
        value = _to_amount(m.group(2), m.group(3))
        if not _is_plausible_amount(value):
            continue
        has_symbol = "¥" in (m.group(1) or "")
        has_unit = bool(m.group(4))
        if has_symbol:
            candidates.append((value, 2))
        elif has_unit:
            candidates.append((value, 3))
        elif m.group(3):
            candidates.append((value, 4))  # 只认带小数的裸数

    return candidates


def _pick_amount(candidates: list[AmountCandidate]) -> float | None:
    """挑金额：先按优先级，同优先级取最大的那个（小票上「合计」常比单笔大）"""
    if not candidates:
        return None
    best = min(c[1] for c in candidates)
    group = [c[0] for c in candidates if c[1] == best]
    return max(group)


def _pick_labeled_text(text: str, labels: list[str], max_len: int) -> str:
    """从标签后取一段文本（值可能在下一行，跳过空行）"""
    for label in labels:
        idx = text.find(label)
        if idx < 0:
            continue
        rest = text[idx + len(label):]
        lines = [
            re.sub(r"^[\s:：]*", "", line).strip()
            for line in re.split(r"[\n\r]", rest)
        ]
        lines = [line for line in lines if line]
        if not lines:
            continue
        value = lines[0]
        # 值行本身只是另一个标签（如「商户」下面又写「交易时间」）→ 放弃，别把噪音当备注
        if re.fullmatch(r"[一-龥]{2,6}", value) and value in DATE_LABELS:
            continue
        return value[:max_len]
    return ""


def _pick_billing_time(text: str, now: datetime) -> int:
    """日期：先看日期标签附近，再全文找绝对日期，最后退回今天"""

    def build(year: int, month: int, day: int) -> int | None:
        if year < 2000 or year > 2100 or month < 1 or month > 12 or day < 1 or day > 31:
            return None
        try:
            date = datetime(
                year, month, day, now.hour, now.minute, now.second
            )
        except ValueError:
            # 跨月进位（如 2 月 30 日）在 JS 里会被 Date 归一化成别的日期
            return None
        # 回读校验，挡掉被归一化过的日期
        if date.month != month or date.day != day:
            return None
        return int(date.timestamp())

    def rel(offset: int) -> int:
        """相对词：今天/昨天/前天/大前天"""
        return int((now + timedelta(days=offset)).timestamp())

    def find_absolute(segment: str) -> int | None:
        full = re.search(
            r"([0-9]{4})\s*[-/年]\s*([0-9]{1,2})\s*[-/月]\s*([0-9]{1,2})\s*日?", segment
        )
        if full:
            ts = build(int(full.group(1)), int(full.group(2)), int(full.group(3)))
            if ts is not None:
                return ts
        short = re.search(r"([0-9]{1,2})\s*[-/月]\s*([0-9]{1,2})\s*日", segment)
        if short:
            ts = build(now.year, int(short.group(1)), int(short.group(2)))
            if ts is not None:
                return ts
        return None

    # 1) 日期标签附近更可信（小票上常有打印时间/活动日期干扰）
    for label in DATE_LABELS:
        idx = text.find(label)
        if idx < 0:
            continue
        segment = text[idx + len(label): idx + len(label) + 24]
        ts = find_absolute(segment)
        if ts is not None:
            return ts

    # 2) 相对日期词（顺序有意义：「大前天」必须先于「前天」判断）
    relative_words: list[tuple[list[str], int]] = [
        (["大前天"], -3),
        (["前天"], -2),
        (["昨天", "昨日"], -1),
        (["今天", "今日"], 0),
    ]
    for words, offset in relative_words:
        if any(w in text for w in words):
            return rel(offset)

    # 3) 全文绝对日期
    ts = find_absolute(text)
    if ts is not None:
        return ts

    # 4) 兜底：今天（保留当前时分秒）
    return int(now.timestamp())


def _pick_type(text: str) -> tuple[str, bool, bool]:
    """收支：先看强支出词，再看收入词，都没有则按支出（记账 App 的多数场景）

    返回 (type, 是否冲突, 是否有依据)：
     - 冲突 = 收入词与支出强信号**同时**命中 → 规则按支出算，但这是猜的；
     - 有依据 = 只命中了一侧（「收到工资」只有收入词、「付款成功」只有支出词）→ 有文本撑着；
     - 两者都 False = 一个方向词都没出现，输出的是记账 App 的默认值，不是判断。

    三态分开是因为方向判反**错了不像错**（金额/分类/时间全都正常，只有余额反了）。
    旧版只暴露「冲突」，于是「纯默认值」被当成了规则的可靠结论 —— 见 service 的三分法。
    """
    has_output = any(w in text for w in OUTPUT_WORDS)
    has_income = any(w in text for w in INCOME_WORDS)
    if has_income and not has_output:
        return "INPUT", False, True
    return "OUTPUT", has_income and has_output, (has_output != has_income)


def _pick_category_by_name(
    categories: list[CategoryRef], names: list[str]
) -> CategoryRef | None:
    """按分类名候选挑一个分类：精确同名优先，其次唯一包含匹配，歧义则放弃"""
    for c in categories:
        if c.name in names:
            return c
    partial = [
        c for c in categories if any(n in c.name or c.name in n for n in names)
    ]
    return partial[0] if len(partial) == 1 else None


def _pick_category(text: str, categories: list[CategoryRef]) -> CategoryRef | None:
    """分类：先用关键词表打语义标签，再在用户分类表里找同名分类；
    关键词没命中时退一步 —— 分类名本身出现在文本里（用户自定义分类靠这条）。
    永远不返回「最接近」的猜测：找不到就 None，让用户自己点一下。
    """
    for group in CATEGORY_KEYWORDS:
        if not any(w in text for w in group["words"]):
            continue
        hit = _pick_category_by_name(categories, group["names"])
        if hit:
            return hit
        # 关键词命中了但用户没有对应分类 → 继续试下一组（别的词可能对得上）

    # 兜底：文本里直接出现了分类名（取最长的那个，避免「餐」压过「餐饮」）
    mentioned = [c for c in categories if len(c.name) >= 2 and c.name in text]
    mentioned.sort(key=lambda c: len(c.name), reverse=True)
    return mentioned[0] if mentioned else None


def parse_bill_text(
    text: str | None,
    categories: list[CategoryRef] | None = None,
    now: datetime | None = None,
) -> ParsedBill:
    """解析入口。

    :param text: 待解析文本（图片：模型照抄的整页原文；语音：ASR 转写）
    :param categories: 用户可用分类（系统 ∪ 私有），顺序即优先级
    :param now: 调用方的「现在」（相对日期与兜底时间都基于它，见 service 的 now 参数）
    """
    categories = categories or []
    now = now or datetime.now()
    warnings: list[str] = []
    normalized = normalize_text(text or "")
    content = normalized.strip()

    amount = _pick_amount(_scan_amounts(content))
    if amount is None:
        warnings.append("没识别出金额，请手动填写")

    category = _pick_category(content, categories)
    if not category:
        warnings.append("没能匹配到分类，请自行选择")

    desc = _pick_labeled_text(content, MERCHANT_LABELS, 50)
    type_, conflict, evidenced = _pick_type(content)

    return ParsedBill(
        type=type_,
        billing_time=_pick_billing_time(content, now),
        category_id=category.id if category else None,
        category_name=category.name if category else None,
        desc=desc,
        confidence="high" if amount is not None and category else "low",
        warnings=warnings,
        amount=amount,
        direction_conflict=conflict,
        direction_evidenced=evidenced,
    )
