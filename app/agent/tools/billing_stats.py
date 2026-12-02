"""账单统计工具（queryBillingStats）—— 逐行移植 nestjs billing-stats.tool.ts。

- is_match：关键字路由（复用 router.is_billing_intent）
- load_system_prompt：注入 billing_stats.py 的 system prompt（替换日期占位符）
- build_tool_schema：OpenAI function schema（与 TS 的 zod describe 描述一致）
- execute：调 billing_repo 查询 → 拼 label / echarts option / replyText，返回与 TS 一致 JSON

注意：PyMySQL 使用 %s 占位符 + 客户端 % 格式化，SQL 里字面 % 必须写成 %%。
"""
import json
import logging
import re
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP

from ...services import billing_repo
from ..prompts import billing_stats as billing_prompt
from ..router import is_billing_intent
from .base import AiTool

logger = logging.getLogger("aiapi.billing_stats")

Dimension = str  # 'platform' | 'billingType' | 'month' | 'day' | 'type'
InOutType = str  # 'INPUT' | 'OUTPUT'
ChartType = str  # 'bar' | 'line' | 'pie'

# 颜色名称 → 十六进制映射（支持中文/英文，echarts 默认色板风格）
COLOR_NAME_MAP = {
    "红": "#ee6666", "红色": "#ee6666", "red": "#ee6666",
    "蓝": "#5470c6", "蓝色": "#5470c6", "blue": "#5470c6",
    "绿": "#91cc75", "绿色": "#91cc75", "green": "#91cc75",
    "黄": "#fac858", "黄色": "#fac858", "yellow": "#fac858",
    "紫": "#9a60b4", "紫色": "#9a60b4", "purple": "#9a60b4",
    "橙": "#fc8452", "橙色": "#fc8452", "orange": "#fc8452",
    "青": "#3ba272", "青色": "#3ba272", "cyan": "#3ba272",
    "粉": "#ee8888", "粉色": "#ee8888", "pink": "#ee8888",
    "灰": "#aaaaaa", "灰色": "#aaaaaa", "gray": "#aaaaaa", "grey": "#aaaaaa",
    "黑": "#333333", "黑色": "#333333", "black": "#333333",
}

# echarts 5.x 默认饼图调色板（16 色，保证不重复）
ECHARTS_DEFAULT_PALETTE = [
    "#5470c6", "#91cc75", "#fac858", "#ee6666", "#73c0de",
    "#3ba272", "#fc8452", "#9a60b4", "#ea7ccc", "#5b8ff9",
    "#5ad8a6", "#5d7092", "#f6bd16", "#e86452", "#6dc8ec",
    "#945fb9",
]

# 维度 → quick_code groupCode 映射（month/day/type 维度无需 quick_code，直接用固定 label）
DIMENSION_TO_GROUP = {
    "platform": "PLATFORM",
    "billingType": "BILLING_TYPE",
}

# type 维度的固定 label 映射
TYPE_LABEL_MAP = {"INPUT": "收入", "OUTPUT": "支出"}


def to_fixed2(value) -> float:
    """JS Number.toFixed(2) 近似：四舍五入到两位小数，返回 float。"""
    d = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(d)


def resolve_color(name: str) -> str:
    """将颜色名解析为十六进制值，不在映射表里的原样返回（支持 #ff0000 格式）。"""
    trimmed = (name or "").strip()
    return COLOR_NAME_MAP.get(trimmed.lower()) or COLOR_NAME_MAP.get(trimmed) or trimmed


def to_number(value) -> float | None:
    """宽松转数字：LLM 常把阈值写成 "80"、"80.0"、"80元"、"¥80" 甚至 "80-200"。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        for ch in ("，", ",", "元", "¥", "￥", "块", " "):
            s = s.replace(ch, "")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def normalize_color_rules(raw) -> list[dict]:
    """容错解析 colorRules。

    LLM 传过来的形状并不可靠：可能是 JSON 字符串、单条 dict、gt 写成字符串、
    color 缺失、甚至写成 "80以上红色" 这样的人话。这里统一成
    `[{gt?: float, lte?: float, color: str}]`，无法识别的条目直接丢掉 ——
    **绝不能让一条脏规则把整个工具调用打成 "工具执行失败"**（那样用户只会
    收到一句道歉，连图都没有）。
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []

    rules: list[dict] = []
    for entry in raw:
        if isinstance(entry, str):
            # 允许 ["超过80红色"] 这种纯字符串
            text = entry.strip()
            m = re.search(r"(\d+(?:\.\d+)?)", text)
            if not m:
                continue
            entry = {"gt": m.group(1), "color": text}

        # 已经过 pydantic（args_schema 的 ColorRule）时是模型实例而不是 dict
        if hasattr(entry, "model_dump"):
            entry = entry.model_dump()

        if not isinstance(entry, dict):
            continue
        gt = to_number(entry.get("gt", entry.get("min", entry.get("greaterThan"))))
        lte = to_number(entry.get("lte", entry.get("max", entry.get("lessEqualThan"))))
        if gt is None and lte is None:
            continue
        color = entry.get("color") or entry.get("colour") or entry.get("hex")
        if not isinstance(color, str) or not color.strip():
            continue
        rules.append({"gt": gt, "lte": lte, "color": color})
    return rules


def normalize_color_map(raw) -> dict:
    """容错解析 colors（按分类着色）：只接受 dict，字符串/列表一律当没传。"""
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items() if isinstance(v, str) and v.strip()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return normalize_color_map(parsed)
        except json.JSONDecodeError:
            return {}
    return {}


def assign_pie_colors(items: list[dict], color_map: dict | None = None) -> list[str]:
    """为饼图每项分配唯一颜色（不重复）。"""
    used = set()
    result: list[str] = []
    # 1. 先应用用户指定的颜色，记录已使用
    user_assigned: list[str | None] = []
    for i in items:
        c = None
        if color_map:
            c = color_map.get(i["label"]) or color_map.get(i["key"])
        if not c:
            user_assigned.append(None)
            continue
        resolved = resolve_color(c)
        used.add(resolved.lower())
        user_assigned.append(resolved)
    # 2. 剩余未分配颜色的项，从调色板取未使用颜色
    palette_idx = 0
    for idx in range(len(items)):
        if user_assigned[idx]:
            result.append(user_assigned[idx])
            continue
        picked = None
        while palette_idx < len(ECHARTS_DEFAULT_PALETTE):
            candidate = ECHARTS_DEFAULT_PALETTE[palette_idx]
            palette_idx += 1
            if candidate.lower() not in used:
                picked = candidate
                break
        if not picked:
            hue = (palette_idx * 137) % 360
            picked = f"hsl({hue}, 65%, 58%)"
            palette_idx += 1
        used.add(picked.lower())
        result.append(picked)
    return result


def calc_date_range(range_enum: str, now: datetime) -> tuple[int, int, str]:
    """计算相对时间范围的起止秒级时间戳（对齐 TS calcDateRange）。"""
    y, m, d = now.year, now.month, now.day
    day_of_week = now.weekday()  # 0=周一, ..., 6=周日

    def to_sec(dt: datetime) -> int:
        return int(dt.timestamp())

    if range_enum == "today":
        return to_sec(datetime(y, m, d)), to_sec(datetime(y, m, d) + timedelta(days=1)), "今天"
    if range_enum == "thisWeek":
        monday_offset = -6 if day_of_week == 6 else 0 - day_of_week  # 周一起算
        start = datetime(y, m, d) + timedelta(days=monday_offset)
        return to_sec(start), to_sec(start + timedelta(days=7)), "本周"
    if range_enum == "thisMonth":
        return to_sec(datetime(y, m, 1)), to_sec(datetime(y + (m == 12), (m % 12) + 1, 1)), "本月"
    if range_enum == "thisYear":
        return to_sec(datetime(y, 1, 1)), to_sec(datetime(y + 1, 1, 1)), "本年"
    return 0, 0, ""


def mask_user_id(user_id: str) -> str:
    """userId 脱敏（日志用）—— 只保留前4后4，中间用 **** 代替。"""
    if len(user_id) <= 8:
        return user_id[:2] + "****"
    return user_id[:4] + "****" + user_id[-4:]


def build_chart_option(
    dimension: Dimension,
    items: list[dict],
    total: float,
    chart_type: ChartType,
    opts: dict | None = None,
) -> dict:
    """构造 echarts option（对齐 TS buildChartOption）。
    注意：TS 里 tooltip/label 的 formatter 是 JS 函数，JSON.stringify 会丢弃，
    因此本函数也不输出这些函数字段（与前端实际收到的 JSON 逐字节一致）。
    """
    opts = opts or {}
    labels = [i["label"] for i in items]
    values = [to_fixed2(i["value"]) for i in items]
    year = opts.get("year")
    month = opts.get("month")
    day_title_suffix = f"（{year}年{month}月）" if dimension == "day" and year and month else ""
    title_map = {
        "platform": "账单金额按平台统计",
        "billingType": "账单金额按分类统计",
        "month": "账单金额按月份统计",
        "day": f"账单金额每日统计{day_title_suffix}",
        "type": "账单金额按收支类型统计",
    }
    title = {"text": title_map[dimension], "left": "center", "textStyle": {"fontSize": 14, "fontWeight": 600}}

    # 按日维度不适合饼图，强制转 bar
    effective_chart_type = "bar" if (dimension == "day" and chart_type == "pie") else chart_type

    # ---- 颜色解析（LLM 传参形状不可信，统一先归一化） ----
    color_map = normalize_color_map(opts.get("colors"))
    color_rules = normalize_color_rules(opts.get("colorRules"))
    has_color_map = len(color_map) > 0
    resolved_item_colors: list[str | None] = []
    if has_color_map:
        for i in items:
            c = color_map.get(i["label"]) or color_map.get(i.get("key"))
            resolved_item_colors.append(resolve_color(c) if c else None)
    else:
        resolved_item_colors = [None] * len(items)
    resolved_single_color = resolve_color(opts["color"]) if opts.get("color") else None

    if effective_chart_type == "pie":
        pie_colors = assign_pie_colors(items, color_map)
        return {
            "title": title,
            "tooltip": {"trigger": "item"},
            "legend": {"orient": "vertical", "left": "left", "top": "middle"},
            "series": [
                {
                    "name": "金额",
                    "type": "pie",
                    "radius": "50%",
                    "data": [
                        {"name": i["label"], "value": to_fixed2(i["value"]),
                         "itemStyle": {"color": pie_colors[idx]}}
                        for idx, i in enumerate(items)
                    ],
                    "emphasis": {
                        "itemStyle": {
                            "shadowBlur": 10,
                            "shadowOffsetX": 0,
                            "shadowColor": "rgba(0, 0, 0, 0.5)",
                        }
                    },
                    "label": {"formatter": "{b}: ¥{c}"},
                }
            ],
        }

    is_line = effective_chart_type == "line"
    is_day = dimension == "day"

    # ---- colorRules 数值着色：为每个数据点计算颜色（优先级最高） ----
    has_color_rules = bool(color_rules)
    per_item_color_by_rule: list[str | None] = [None] * len(items)
    if has_color_rules:
        sorted_rules = sorted(
            color_rules,
            key=lambda r: r["gt"] if r.get("gt") is not None else float("-inf"),
            reverse=True,
        )

        def color_for_item(item: dict) -> str | None:
            for rule in sorted_rules:
                gt = rule.get("gt")
                lte = rule.get("lte")
                if gt is not None and item["value"] > gt:
                    if lte is not None and item["value"] > lte:
                        continue
                    return resolve_color(rule.get("color", ""))
                if lte is not None and item["value"] <= lte and gt is None:
                    return resolve_color(rule.get("color", ""))
            return None

        per_item_color_by_rule = [color_for_item(i) for i in items]

    # bar/line: 有 colors 映射时每个柱子单独设色
    has_per_item_color = has_color_map and any(c is not None for c in resolved_item_colors)
    if has_color_rules or has_per_item_color:
        series_data = []
        for idx, v in enumerate(values):
            final_color = per_item_color_by_rule[idx] or resolved_item_colors[idx]
            if final_color:
                item_style = {"color": final_color}
                if not is_line:
                    item_style["borderRadius"] = [4, 4, 0, 0]
                series_data.append({"value": v, "itemStyle": item_style})
            else:
                series_data.append(v)
    else:
        series_data = values

    if has_color_rules or has_per_item_color:
        series_item_style = None
    elif resolved_single_color:
        if is_line:
            series_item_style = {"color": resolved_single_color}
        else:
            series_item_style = {"color": resolved_single_color, "borderRadius": [4, 4, 0, 0]}
    else:
        if is_line:
            series_item_style = {"color": "#5470c6"}
        else:
            series_item_style = {"color": "#5470c6", "borderRadius": [4, 4, 0, 0]}

    # x 轴标签旋转：按日维度超 16 天转 45°，其他超 6 项转 30°
    rotate = (45 if len(labels) > 16 else 0) if is_day else (30 if len(labels) > 6 else 0)

    series: dict = {
        "name": "金额",
        "type": "line" if is_line else "bar",
        "data": series_data,
        "smooth": is_line,
        "label": {"show": True, "position": "top"},
    }
    if series_item_style is not None:
        series["itemStyle"] = series_item_style
    if is_line:
        series["areaStyle"] = {"opacity": 0.15}

    option: dict = {
        "title": title,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line" if is_line else "shadow"}},
        "grid": {"left": "3%", "right": "4%", "bottom": "10%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels,
                  "axisLabel": {"interval": 0, "rotate": rotate}},
        "yAxis": {"type": "value", "name": "金额(元)", "axisLabel": {"formatter": "{value}"}},
        "series": [series],
    }

    # visualMap 仅作为图例指示器（颜色已在 data 数组中逐项设好）
    if has_color_rules:
        sorted_rules = sorted(
            color_rules,
            key=lambda r: r["gt"] if r.get("gt") is not None else float("-inf"),
            reverse=True,
        )
        pieces = []
        for idx, rule in enumerate(sorted_rules):
            piece: dict = {"color": resolve_color(rule.get("color", ""))}
            if rule.get("gt") is not None:
                piece["gt"] = rule["gt"]
            if rule.get("lte") is not None:
                piece["lte"] = rule["lte"]
            elif idx > 0 and sorted_rules[idx - 1].get("gt") is not None:
                piece["lte"] = sorted_rules[idx - 1]["gt"]
            pieces.append(piece)
        option["visualMap"] = {
            "type": "piecewise",
            "pieces": pieces,
            "outOfRange": {"color": "#5470c6"},
            "show": True,
            "right": 10,
            "top": "middle",
            "textStyle": {"fontSize": 11},
        }

    return option


def build_multi_line_option(
    x_labels: list[str],
    series: list[dict],
    *,
    x_dimension: str,
    title: str,
    opts: dict | None = None,
) -> dict:
    """多折线 option：横轴时间，每个拆分维度（分类/平台/收支）一条线。

    `series[i] = {key, name, data, total}`，data 与 x_labels 等长，缺失点为 None
    （配合 connectNulls，避免把「那天没数据」画成 0 元）。
    """
    opts = opts or {}
    color_map = normalize_color_map(opts.get("colors"))

    used: set[str] = set()
    palette_idx = 0
    colors: list[str] = []
    for idx, item in enumerate(series):
        c = color_map.get(item["name"]) or color_map.get(item["key"])
        color = resolve_color(c) if c else ""
        if not color:
            while palette_idx < len(ECHARTS_DEFAULT_PALETTE):
                candidate = ECHARTS_DEFAULT_PALETTE[palette_idx]
                palette_idx += 1
                if candidate.lower() not in used:
                    color = candidate
                    break
            if not color:
                hue = (palette_idx * 137) % 360
                color = f"hsl({hue}, 65%, 58%)"
                palette_idx += 1
        used.add(color.lower())
        colors.append(color)

    rotate = (
        (45 if len(x_labels) > 16 else 0)
        if x_dimension == "day"
        else (30 if len(x_labels) > 6 else 0)
    )

    return {
        "title": {
            "text": title,
            "left": "center",
            "textStyle": {"fontSize": 14, "fontWeight": 600},
        },
        "tooltip": {"trigger": "axis"},
        "legend": {
            "type": "scroll",
            "top": 28,
            "data": [s["name"] for s in series],
        },
        "grid": {
            "left": "3%",
            "right": "4%",
            "bottom": "10%",
            "top": 64,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": x_labels,
            "axisLabel": {"interval": 0, "rotate": rotate},
        },
        "yAxis": {
            "type": "value",
            "name": "金额(元)",
            "axisLabel": {"formatter": "{value}"},
        },
        "series": [
            {
                "name": s["name"],
                "type": "line",
                "data": s["data"],
                "smooth": True,
                "connectNulls": True,
                "showSymbol": len(x_labels) <= 12,
                "itemStyle": {"color": colors[idx]},
                "lineStyle": {"color": colors[idx]},
                "label": {"show": False},
            }
            for idx, s in enumerate(series)
        ],
    }


class BillingStatsTool(AiTool):
    """账单统计工具。"""

    tool_name = "queryBillingStats"
    description = "查询账单金额统计（按平台/分类/月份/每日/收支类型分组 + echarts 图表，支持多折线拆分）"

    # ---- AiTool 接口 ----

    def is_match(self, text: str) -> bool:
        return is_billing_intent(text)

    def load_system_prompt(self) -> str:
        now = datetime.now()
        placeholders = {
            "CURRENT_YEAR": now.year,
            "CURRENT_YEAR_LAST": now.year - 1,
            "CURRENT_MONTH": now.month,
            "TODAY": now.strftime("%Y-%m-%d"),
        }
        return re.sub(
            r"\{([A-Z_]+)\}",
            lambda m: str(placeholders[m.group(1)]) if m.group(1) in placeholders else m.group(0),
            billing_prompt.BILLING_SYSTEM_PROMPT,
        )

    def build_tool_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": "查询账单金额统计。按指定维度（platform=平台，billingType=账单分类，month=按月份，day=按指定月内每天1-31号，type=按收支）对所有有效账单的 value 金额求和（SUM），返回各分组的金额、占比及 echarts 图表配置。支持按年份/月份筛选时间范围，支持按收支类型（INPUT=收入，OUTPUT=支出）筛选。支持相对时间范围 dateRange（today=今天，thisWeek=本周，thisMonth=本月，thisYear=本年），优先于 year/month。支持自定义图表颜色：color 参数设整体颜色，colors 参数设每个分类的颜色映射，colorRules 参数按数值大小着色（如超过100红色）。支持多折线：chartType='line' 且 dimension='day'/'month' 时传 splitBy（platform/billingType/type），每个拆分项一条折线（如\"每个分类一条线\"\"各平台趋势对比\"）。当用户询问\"按平台/分类/月份/收支统计花了多少钱\"\"今天花了多少\"\"本周账单\"\"本月支出\"\"今年总收入\"\"支出多少画饼图\"\"收入支出对比\"\"本月每天支出\"\"每日明细\"\"8月每天账单\"\"超过100的用红色显示\"等问题时调用此工具。默认生成柱状图，若用户指定图表类型则按指定生成。按日维度(day)必须指定 year+month；若未传则默认当前真实年/月。当指定了时间范围但该范围内无数据时，工具直接返回一句纯文本\"今天/本周/本月/本年/X年X月没有找到数据\"，不会查其他时间的数据。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dimension": {
                            "type": "string",
                            "enum": ["platform", "billingType", "month", "day", "type"],
                            "description": "统计维度：'platform'=按平台，'billingType'=按账单分类，'month'=按月份分组，'day'=按指定月内的每一天(1号~31号)分组（必须同时传 year 和 month；若不传则默认当前年/当前月），'type'=按收支类型（收入/支出）分组",
                        },
                        "chartType": {
                            "type": "string",
                            "enum": ["bar", "line", "pie"],
                            "description": "图表类型：'bar'=柱状图(默认)，'line'=折线图，'pie'=饼图。用户指定时按指定类型生成，未指定则用 bar。按日维度(day)默认 bar，用户说趋势/走势时用 line。",
                        },
                        "year": {
                            "type": "integer",
                            "description": "筛选年份，如 2024。不传则不按年筛选（当 dimension=day 时不传默认=当前真实年份）",
                        },
                        "month": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 12,
                            "description": "筛选月份(1-12)，需配合 year 使用，如 year=2024&month=3 表示 2024年3月。当 dimension=day 时不传则默认=当前真实月份",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["INPUT", "OUTPUT"],
                            "description": "按收支类型筛选：'INPUT'=只统计收入，'OUTPUT'=只统计支出。不传则同时统计收入和支出。",
                        },
                        "dateRange": {
                            "type": "string",
                            "enum": ["today", "thisWeek", "thisMonth", "thisYear"],
                            "description": "相对时间范围（优先于 year/month）：'today'=今天/今日，'thisWeek'=本周/这周(周一到周日)，'thisMonth'=本月/这个月，'thisYear'=今年/本年。传此参数时工具自动计算时间范围，不需再传 year/month。",
                        },
                        "splitBy": {
                            "type": "string",
                            "enum": ["platform", "billingType", "type"],
                            "description": "多折线拆分维度（仅 chartType='line' 时生效）：dimension 用 'day' 或 'month' 作时间轴，splitBy 决定每个类目一条折线。'platform'=按平台，'billingType'=按账单分类，'type'=按收支。用户说'每个分类一条折线''各平台趋势对比''收入和支出走势对比'时使用；普通折线不要传。",
                        },
                        "color": {
                            "type": "string",
                            "description": "整体图表颜色，支持中文（\"红色\"\"蓝色\"）、英文（\"red\"\"blue\"）、十六进制（\"#ff0000\"）。用户指定单一颜色时用此参数。",
                        },
                        "colors": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "每个分类/平台的颜色映射，key=分类名(label)，value=颜色。用户指定每个分类不同颜色时用此参数，如 {\"医疗\":\"红色\",\"教育\":\"蓝色\"}。",
                        },
                        "colorRules": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "gt": {"type": "number", "description": "大于此值时应用该颜色"},
                                    "lte": {"type": "number", "description": "小于等于此值时应用该颜色（可选，不传则只检查 gt）"},
                                    "color": {"type": "string", "description": "满足条件时应用的颜色，如\"红色\"、\"blue\"、\"#ff0000\""},
                                },
                            },
                            "description": "按数值大小着色规则（仅柱状图/折线图）。如\"超过100红色，超过50黄色\" → [{gt:100,color:\"红色\"},{gt:50,color:\"黄色\"}]。工具自动按 gt 从大到小排序匹配，不匹配任何规则的柱子用默认蓝色。",
                        },
                    },
                    "required": ["dimension"],
                },
            },
        }

    async def execute(self, args: dict, user_id: str | None) -> str:
        """工具执行入口（返回与 TS 完全一致的 JSON 字符串）。"""
        # P0: 强制 userId 非空 —— AI 统计必须限定到当前登录用户（数据隔离）
        if not user_id:
            raise ValueError("用户未登录，无法执行账单统计")

        now = datetime.now()
        real_year = now.year
        real_month = now.month

        # 入参
        dimension = args.get("dimension")
        chart_type = args.get("chartType") or "bar"
        year = args.get("year")
        month = args.get("month")
        type_filter = args.get("type")
        date_range = args.get("dateRange")

        # ---------- 按日维度(day) 预处理：缺 year/month 自动补成当前真实年月 ----------
        if dimension == "day":
            year = year or real_year
            month = month or real_month

        # P2: 审计日志 - 入口
        logger.info(
            "[execute] start uid=%s dim=%s year=%s month=%s type=%s",
            mask_user_id(user_id), dimension, year or "-", month or "-", type_filter or "-",
        )

        is_month_dim = dimension == "month"
        is_day_dim = dimension == "day"
        is_type_dim = dimension == "type"

        # 分组表达式从白名单取值，杜绝 SQL 注入
        group_expr = billing_repo.DIMENSION_GROUP_EXPR[dimension]

        # ---- 时间范围过滤：dateRange 优先于 year/month ----
        time_desc = ""
        start_sec = None
        end_sec = None
        if date_range:
            start_sec, end_sec, time_desc = calc_date_range(date_range, now)
        elif year:
            # 与 TS 一致（JS 月份 0 下标）：month=3 → start=3月1日，end=4月1日
            start_sec = int(datetime(year, month or 1, 1).timestamp())
            if is_day_dim:
                end_sec = int(_add_months(datetime(year, month or 1, 1), 1).timestamp())
            else:
                end_sec = int(_add_months(datetime(year, month or 12, 1), 1).timestamp())
            time_desc = f"{year}年{month}月" if month else f"{year}年"

        # ==================== 多折线：时间轴 × 拆分维度 ====================
        # 仅 line + month/day 生效；每个拆分项（分类/平台/收支）一条线。
        split_by = args.get("splitBy")
        if (
            isinstance(split_by, str)
            and split_by
            and chart_type == "line"
            and dimension in ("month", "day")
            and split_by in billing_repo.DIMENSION_GROUP_EXPR
            and split_by not in ("month", "day")
        ):
            if split_by == "billingType":
                # 新账单分类在 billing_category，旧 billingType 列为空 —— 必须 COALESCE
                series_expr = "COALESCE(category.name, NULLIF(billing.billingType, ''))"
                join_category = True
            else:
                series_expr = billing_repo.DIMENSION_GROUP_EXPR[split_by]
                join_category = False

            multi_rows = await billing_repo.query_billing_stats_multi(
                x_expr=group_expr,
                series_expr=series_expr,
                user_id=user_id,
                type_filter=type_filter,
                start_sec=start_sec,
                end_sec=end_sec,
                join_category=join_category,
            )

            if not multi_rows:
                logger.info(
                    "[execute] multi empty uid=%s x=%s split=%s %s无数据",
                    mask_user_id(user_id), dimension, split_by, time_desc,
                )
                return f"{time_desc}没有找到数据" if (date_range or year or month) else "暂无账单数据"

            x_keys = sorted({str(r["key"]) for r in multi_rows})
            x_labels = [
                (f"{int(k)}日" if dimension == "day" else k) for k in x_keys
            ]

            if split_by == "type":
                split_label_map = TYPE_LABEL_MAP
            else:
                split_label_map = await billing_repo.fetch_quick_code_labels(
                    DIMENSION_TO_GROUP[split_by]
                )

            buckets: dict[str, dict[str, float]] = {}
            for r in multi_rows:
                sk = str(r["seriesKey"])
                label = split_label_map.get(sk) or sk
                buckets.setdefault(label, {})[str(r["key"])] = float(r["sumValue"]) or 0.0

            series_list: list[dict] = []
            for label, value_map in buckets.items():
                series_total = sum(value_map.values())
                series_list.append(
                    {
                        "key": label,
                        "name": label,
                        "data": [
                            to_fixed2(value_map[k]) if k in value_map else None
                            for k in x_keys
                        ],
                        "total": series_total,
                    }
                )
            series_list.sort(key=lambda s: s["total"], reverse=True)

            # 类目太多时只画前 N 条，其余并成「其他」——否则图例和线条糊成一团
            MAX_LINES = 12
            if len(series_list) > MAX_LINES:
                head = series_list[: MAX_LINES - 1]
                tail = series_list[MAX_LINES - 1:]
                other_data = [
                    to_fixed2(sum((s["data"][idx] or 0) for s in tail))
                    for idx in range(len(x_keys))
                ]
                head.append(
                    {
                        "key": "其他",
                        "name": "其他",
                        "data": other_data,
                        "total": sum(s["total"] for s in tail),
                    }
                )
                series_list = head

            x_dim_label = {"month": "月份", "day": "每日"}[dimension]
            split_dim_label = {
                "platform": "平台",
                "billingType": "账单分类",
                "type": "收支类型",
            }[split_by]
            title = f"账单金额按{x_dim_label}趋势（按{split_dim_label}拆分）"

            chart_option = None
            if series_list:
                try:
                    chart_option = build_multi_line_option(
                        x_labels,
                        series_list,
                        x_dimension=dimension,
                        title=title,
                        opts={"colors": args.get("colors")},
                    )
                except Exception as e:  # noqa: BLE001
                    logger.error(
                        "[execute] multi line option 失败 x=%s split=%s: %s",
                        dimension, split_by, e, exc_info=True,
                    )
                    chart_option = None

            total = sum(s["total"] for s in series_list)
            lines = [f"{s['name']}：{s['total']:.2f} 元" for s in series_list]
            chart_json = (
                json.dumps(chart_option, ensure_ascii=False, separators=(",", ":"))
                if chart_option
                else ""
            )
            chart_block = f"<<<chart>>>{chart_json}<<<end>>>" if chart_json else ""
            reply_text = (
                f"你的账单按{x_dim_label}统计、按{split_dim_label}拆分如下：\n\n"
                f"{chr(10).join(lines)}\n"
                f"以下是各{split_dim_label}的{x_dim_label}趋势折线：\n"
                f"{chart_block}"
            )

            logger.info(
                "[execute] multi done uid=%s x=%s split=%s points=%s series=%s",
                mask_user_id(user_id), dimension, split_by, len(x_keys), len(series_list),
            )

            return json.dumps(
                {
                    "replyText": reply_text,
                    "dimension": dimension,
                    "dimensionLabel": x_dim_label,
                    "splitBy": split_by,
                    "splitByLabel": split_dim_label,
                    "type": type_filter or None,
                    "typeLabel": TYPE_LABEL_MAP.get(type_filter) if type_filter else None,
                    "year": year or None,
                    "month": month or None,
                    "allowedLabels": [s["name"] for s in series_list],
                    "items": [
                        {
                            "key": s["key"],
                            "label": s["name"],
                            "value": to_fixed2(s["total"]),
                        }
                        for s in series_list
                    ],
                    "total": to_fixed2(total),
                    "chartOption": chart_option,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # ORDER BY：月份/日维度按分组表达式（天然时间正序），其他按金额降序
        order_expr = f"{group_expr} ASC" if (is_month_dim or is_day_dim) else "sumValue DESC"

        rows = await billing_repo.query_billing_stats(
            group_expr=group_expr,
            user_id=user_id,
            type_filter=type_filter,
            start_sec=start_sec,
            end_sec=end_sec,
            skip_empty_check=(is_month_dim or is_day_dim or is_type_dim),
            order_by=order_expr,
        )

        # ==================== 指定时间范围无数据：直接返回纯文本 ====================
        if not rows and (date_range or year or month):
            logger.info("[execute] empty uid=%s dim=%s %s无数据", mask_user_id(user_id), dimension, time_desc)
            return f"{time_desc}没有找到数据"

        # ---------------- label 映射 ----------------
        label_map: dict[str, str] = {}
        if is_type_dim:
            label_map = dict(TYPE_LABEL_MAP)
        elif not is_month_dim and not is_day_dim:
            label_map = await billing_repo.fetch_quick_code_labels(DIMENSION_TO_GROUP[dimension])

        items: list[dict] = []
        for r in rows:
            if is_day_dim:
                day_num = int(r["key"])
                label = f"{day_num}日"
            elif is_month_dim:
                label = r["key"]
            else:
                label = label_map.get(r["key"]) or r["key"]
            items.append({"key": r["key"], "label": label, "value": float(r["sumValue"]) or 0.0})

        total = sum(i["value"] for i in items)

        # 颜色参数先归一化一次：后面拼 option 和拼 replyText 都用这一份，
        # 免得 LLM 把 colorRules 写成字符串/字符串阈值时两处各自崩一次。
        color_rules = normalize_color_rules(args.get("colorRules"))
        color_map = normalize_color_map(args.get("colors"))

        chart_option = None
        if items:
            try:
                chart_option = build_chart_option(
                    dimension, items, total, chart_type,
                    {
                        "year": year or None,
                        "month": month or None,
                        "color": args.get("color"),
                        "colors": color_map,
                        "colorRules": color_rules,
                    },
                )
            except Exception as e:  # noqa: BLE001
                # 图表拼不出来就退化成一串数字的文字回复 —— 比让整个工具调用
                # 失败（用户只收到"系统错误"道歉）有用得多。
                logger.error(
                    "[execute] build_chart_option 失败 dim=%s chartType=%s: %s",
                    dimension, chart_type, e, exc_info=True,
                )
                chart_option = None

        dimension_label_map = {
            "platform": "平台",
            "billingType": "账单分类",
            "month": "月份",
            "day": "每日",
            "type": "收支类型",
        }

        allowed_labels = list(dict.fromkeys(i["label"] for i in items))

        # replyText：工具直接生成的完整回复文本（含文字分析 + <<<chart>>> 标记）
        if not items:
            reply_text = "暂无账单数据"
        else:
            chart_type_name = "饼图" if chart_type == "pie" else ("折线图" if chart_type == "line" else "柱状图")
            dim_label = dimension_label_map[dimension]
            lines = [f"{i['label']}：{i['value']:.2f} 元" for i in items]
            color_hint = ""
            if color_rules:
                rule_descs = []
                for r in color_rules:
                    color_name = r.get("color", "")
                    # :g 去掉 200.0 这种尾巴，回复里写成「超过200元」而不是「超过200.0元」
                    if r.get("gt") is not None and r.get("lte") is not None:
                        rule_descs.append(f"{r['lte']:g}~{r['gt']:g}元{color_name}")
                    elif r.get("gt") is not None:
                        rule_descs.append(f"超过{r['gt']:g}元{color_name}")
                    elif r.get("lte") is not None:
                        rule_descs.append(f"{r['lte']:g}元以下{color_name}")
                    else:
                        rule_descs.append(color_name)
                color_hint = f"（{'，'.join(rule_descs)}）"
            chart_json = json.dumps(chart_option, ensure_ascii=False, separators=(",", ":")) if chart_option else ""
            reply_text = (
                f"你的账单按{dim_label}统计如下{color_hint}：\n\n"
                f"{chr(10).join(lines)}\n"
                f"以下是{dim_label}统计{chart_type_name}：\n"
                f"{f'<<<chart>>>{chart_json}<<<end>>>' if chart_json else ''}"
            )

        # P2: 审计日志 - 出口
        logger.info(
            "[execute] done uid=%s dim=%s groups=%s total=%s labels=[%s]",
            mask_user_id(user_id), dimension, len(items), to_fixed2(total),
            ", ".join(f"{i['label']}:¥{i['value']:.2f}" for i in items),
        )

        return json.dumps(
            {
                "replyText": reply_text,
                "dimension": dimension,
                "dimensionLabel": dimension_label_map[dimension],
                "type": type_filter or None,
                "typeLabel": TYPE_LABEL_MAP.get(type_filter) if type_filter else None,
                "year": year or None,
                "month": month or None,
                "allowedLabels": allowed_labels,
                "items": items,
                "total": to_fixed2(total),
                "chartOption": chart_option,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def _add_months(dt: datetime, n: int) -> datetime:
    """把月份偏移 n 个月（支持跨年，对齐 JS new Date(year, monthIndex, 1) 的滚动语义）。"""
    total = dt.month - 1 + n
    y = dt.year + total // 12
    m = total % 12 + 1
    return datetime(y, m, dt.day)
