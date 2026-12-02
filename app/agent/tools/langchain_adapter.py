"""LangChain 工具适配层 —— 把 AiTool 包成 langchain-core 的 StructuredTool。

- BillingStatsArgs：对齐 build_tool_schema()['function']['parameters'] 的 pydantic 参数模型
  （字段名保持 camelCase，描述逐条对应，供 bind_tools 生成 OpenAI function schema）
- build_langchain_tool：StructuredTool.from_function + coroutine，user_id 从
  RunnableConfig.configurable 注入（工具不直接面向模型暴露用户维度）
"""
import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from .base import AiTool
from .billing_stats import normalize_color_map, normalize_color_rules

# 枚举字段的常见歪写法（中文/大小写/近义词）。只做**等价替换**，不做语义猜测：
# 认不出来就原样交给 Literal 报错，让模型自己按错误信息改，而不是悄悄猜一个。
_DIMENSION_ALIASES = {
    "platform": "platform", "平台": "platform", "按平台": "platform",
    "billingtype": "billingType", "分类": "billingType", "账单分类": "billingType",
    "类别": "billingType", "category": "billingType",
    "month": "month", "月份": "month", "按月": "month",
    "day": "day", "每天": "day", "按日": "day", "按天": "day", "日期": "day", "date": "day",
    "type": "type", "收支": "type", "收支类型": "type", "类型": "type",
}
_CHART_ALIASES = {
    "bar": "bar", "柱状图": "bar", "柱形图": "bar",
    "line": "line", "折线图": "line", "曲线图": "line",
    "pie": "pie", "饼图": "pie", "饼状图": "pie", "环形图": "pie",
}
_TYPE_ALIASES = {
    "input": "INPUT", "in": "INPUT", "income": "INPUT", "收入": "INPUT",
    "output": "OUTPUT", "out": "OUTPUT", "expense": "OUTPUT", "支出": "OUTPUT",
}
_DATE_RANGE_ALIASES = {
    "today": "today", "今天": "today", "今日": "today",
    "thisweek": "thisWeek", "本周": "thisWeek", "这周": "thisWeek",
    "thismonth": "thisMonth", "本月": "thisMonth", "这个月": "thisMonth",
    "thisyear": "thisYear", "今年": "thisYear", "本年": "thisYear",
}
_SPLIT_ALIASES = {
    "platform": "platform", "平台": "platform", "按平台": "platform",
    "billingtype": "billingType", "分类": "billingType", "账单分类": "billingType",
    "类别": "billingType", "category": "billingType",
    "type": "type", "收支": "type", "收支类型": "type", "类型": "type",
}
_SPLIT_VALUES = {"platform", "billingType", "type"}


def _alias(value: Any, table: dict[str, str]) -> Any:
    """查表换成枚举值（先原样、再小写）；查不到原样返回。"""
    if isinstance(value, str):
        key = value.strip()
        return table.get(key) or table.get(key.lower(), value)
    return value


class ColorRule(BaseModel):
    """colorRules 单条规则：按数值区间着色。"""

    gt: float | None = Field(None, description="大于此值时应用该颜色")
    lte: float | None = Field(None, description="小于等于此值时应用该颜色（可选，不传则只检查 gt）")
    color: str = Field(..., description='满足条件时应用的颜色，如"红色"、"blue"、"#ff0000"')


class BillingStatsArgs(BaseModel):
    """账单统计工具入参（对应 build_tool_schema 的 parameters）。"""

    dimension: Literal["platform", "billingType", "month", "day", "type"] = Field(
        ...,
        description="统计维度：'platform'=按平台，'billingType'=按账单分类，'month'=按月份分组，"
        "'day'=按指定月内的每一天(1号~31号)分组（必须同时传 year 和 month；若不传则默认当前年/当前月），"
        "'type'=按收支类型（收入/支出）分组",
    )
    chartType: Literal["bar", "line", "pie"] = Field(
        "bar",
        description="图表类型：'bar'=柱状图(默认)，'line'=折线图，'pie'=饼图。按日维度(day)默认 bar。",
    )
    year: int | None = Field(None, description="筛选年份，如 2024。不传则不按年筛选（dimension=day 时默认=当前真实年份）")
    month: int | None = Field(
        None, ge=1, le=12,
        description="筛选月份(1-12)，需配合 year 使用。dimension=day 时不传则默认=当前真实月份",
    )
    type: Literal["INPUT", "OUTPUT"] | None = Field(
        None,
        description="按收支类型筛选：'INPUT'=只统计收入，'OUTPUT'=只统计支出。不传则同时统计收入和支出。",
    )
    dateRange: Literal["today", "thisWeek", "thisMonth", "thisYear"] | None = Field(
        None,
        description="相对时间范围（优先于 year/month）：'today'=今天/今日，'thisWeek'=本周/这周，"
        "'thisMonth'=本月/这个月，'thisYear'=今年/本年。",
    )
    splitBy: Literal["platform", "billingType", "type"] | None = Field(
        None,
        description="多折线拆分维度（仅 chartType='line' 且 dimension='day'/'month' 时生效）："
        "'platform'=按平台，'billingType'=按账单分类，'type'=按收支。"
        "用户说'每个分类一条折线''各平台趋势对比'时使用；普通折线不要传。",
    )
    color: str | None = Field(
        None,
        description='整体图表颜色，支持中文（"红色""蓝色"）、英文（"red""blue"）、十六进制（"#ff0000"）',
    )
    colors: dict[str, str] | None = Field(
        None,
        description='每个分类/平台的颜色映射，key=分类名(label)，value=颜色，如 {"医疗":"红色","教育":"蓝色"}',
    )
    colorRules: list[ColorRule] | None = Field(
        None,
        description='按数值大小着色规则（仅柱状图/折线图）。如 "超过100红色，超过50黄色" → [{gt:100,color:"红色"},{gt:50,color:"黄色"}]',
    )

    # ---------- 容错：LLM 传歪了不能直接 ValidationError ----------

    @field_validator("colorRules", mode="before")
    @classmethod
    def _coerce_color_rules(cls, v: Any) -> Any:
        """把 colorRules 摊成 list[dict]。

        LLM 实测会写成 JSON 字符串（'[{"gt":80,...}]'）、单个 dict、阈值带引号/带单位
        （"80"、"¥200"）—— 这些在 pydantic 严格校验下都是 ValidationError，
        而 StructuredTool 的校验失败会被 LangGraph 当成「工具执行失败」回灌给模型，
        用户最终只看到一句「系统错误，请稍后重试」的道歉。这里先过一遍工具内的
        归一化函数（与 execute 用的是同一套），校验就只剩「是不是 ColorRule 形状」。
        """
        if v is None:
            return None
        return normalize_color_rules(v)

    @field_validator("colors", mode="before")
    @classmethod
    def _coerce_colors(cls, v: Any) -> Any:
        """colors 同理：允许 JSON 字符串，非 str→str 的映射按空处理而不是报错。"""
        if v is None:
            return None
        return normalize_color_map(v) or None

    @field_validator("dimension", mode="before")
    @classmethod
    def _coerce_dimension(cls, v: Any) -> Any:
        """中文维度名 → 枚举值。**不做兜底猜测**：认不出来就原样交给 Literal 报错，
        模型能从错误信息里改对；猜错维度会静默答出一份错的数据。"""
        return _alias(v, _DIMENSION_ALIASES)

    @field_validator("chartType", mode="before")
    @classmethod
    def _coerce_chart_type(cls, v: Any) -> Any:
        """LLM 常写 "柱状图"/"饼图" → 认不出来就按柱状图（工具的默认值）。

        注意 `or "bar"` 不够：_alias 查不到时会原样返回「随便」这种真值，
        Literal 校验直接炸。必须显式校验落在枚举值里才认，否则一律回退 bar。
        """
        mapped = _alias(v, _CHART_ALIASES)
        return mapped if mapped in ("bar", "line", "pie") else "bar"

    @field_validator("type", mode="before")
    @classmethod
    def _coerce_billing_type(cls, v: Any) -> Any:
        """「收入和支出」「全部」「all」= 不筛（None）；其余按表换成 INPUT/OUTPUT。"""
        if isinstance(v, str) and v.strip().lower() in {"all", "both", "全部", "收支", "都要", "都要统计"}:
            return None
        return _alias(v, _TYPE_ALIASES)

    @field_validator("dateRange", mode="before")
    @classmethod
    def _coerce_date_range(cls, v: Any) -> Any:
        return _alias(v, _DATE_RANGE_ALIASES)

    @field_validator("splitBy", mode="before")
    @classmethod
    def _coerce_split_by(cls, v: Any) -> Any:
        """认不出来就当作不拆分（回退单折线），别让一个脏参数把工具调用打失败。"""
        if v is None:
            return None
        mapped = _alias(v, _SPLIT_ALIASES)
        return mapped if mapped in _SPLIT_VALUES else None

    @field_validator("year", "month", mode="before")
    @classmethod
    def _coerce_period(cls, v: Any) -> Any:
        """把「2026年」「8月」转成 2026、8；取不到数字就当没传（None）。"""
        if v is None or isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else None


def build_langchain_tool(ai_tool: AiTool) -> StructuredTool:
    """把 AiTool 实例包装成 langchain StructuredTool。

    用户身份通过 RunnableConfig.configurable['user_id'] 注入（每个请求独立），
    工具 schema 用 BillingStatsArgs 保证与 build_tool_schema 描述一致。
    """

    async def _run(config: RunnableConfig, **kwargs):
        user_id = (config.get("configurable") or {}).get("user_id")
        return await ai_tool.execute(kwargs, user_id)

    return StructuredTool.from_function(
        coroutine=_run,
        name=ai_tool.tool_name,
        description=ai_tool.description,
        args_schema=BillingStatsArgs,
    )
