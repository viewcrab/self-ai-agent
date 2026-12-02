"""账单统计工具单测：金额格式化 / 颜色 / 日期范围 / echarts option 形状 / schema。"""
from datetime import datetime

from app.agent.tools.billing_stats import (
    BillingStatsTool,
    assign_pie_colors,
    build_chart_option,
    calc_date_range,
    mask_user_id,
    normalize_color_map,
    normalize_color_rules,
    resolve_color,
    to_fixed2,
)


def test_to_fixed2_rounding():
    assert to_fixed2(3.14159) == 3.14
    assert to_fixed2(2.675) == 2.68  # Decimal ROUND_HALF_UP（对齐 TS 移植选择）
    assert to_fixed2(100) == 100.0
    assert to_fixed2("99.999") == 100.0


def test_resolve_color():
    assert resolve_color("红色") == "#ee6666"
    assert resolve_color("red") == "#ee6666"
    assert resolve_color("#ff0000") == "#ff0000"
    assert resolve_color("") == ""


def test_assign_pie_colors_unique():
    items = [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}, {"key": "c", "label": "c"}]
    colors = assign_pie_colors(items, {"b": "红色"})
    assert len(colors) == 3
    assert len(set(c.lower() for c in colors)) == 3  # 全部不重复
    assert colors[1] == "#ee6666"  # 用户指定颜色优先


def test_calc_date_range_this_month():
    now = datetime(2026, 8, 17)
    start, end, desc = calc_date_range("thisMonth", now)
    assert start == int(datetime(2026, 8, 1).timestamp())
    assert end == int(datetime(2026, 9, 1).timestamp())
    assert desc == "本月"


def test_calc_date_range_today():
    now = datetime(2026, 8, 17)
    start, end, desc = calc_date_range("today", now)
    assert start == int(datetime(2026, 8, 17).timestamp())
    assert end == int(datetime(2026, 8, 18).timestamp())
    assert desc == "今天"


def test_mask_user_id():
    assert mask_user_id("annod") == "an****"
    assert mask_user_id("123456789012") == "1234****9012"


def test_build_chart_option_bar_shape():
    items = [{"key": "jd", "label": "京东", "value": 316.8}, {"key": "tb", "label": "淘宝", "value": 12.2}]
    opt = build_chart_option("platform", items, 329.0, "bar")
    assert opt["xAxis"]["data"] == ["京东", "淘宝"]
    assert opt["series"][0]["type"] == "bar"
    assert opt["series"][0]["data"] == [316.8, 12.2]
    assert opt["yAxis"]["name"] == "金额(元)"


def test_normalize_color_rules_accepts_json_string():
    rules = normalize_color_rules('[{"gt":200,"color":"红色"},{"gt":80,"color":"黄色"}]')
    assert rules == [
        {"gt": 200.0, "lte": None, "color": "红色"},
        {"gt": 80.0, "lte": None, "color": "黄色"},
    ]


def test_normalize_color_rules_coerces_string_numbers_and_single_dict():
    # LLM 常见写法：单条 dict 而不是数组，阈值带引号/带单位
    assert normalize_color_rules({"gt": "80", "color": "黄色"}) == [
        {"gt": 80.0, "lte": None, "color": "黄色"}
    ]
    assert normalize_color_rules({"gt": "¥200", "lte": "80元", "color": "#ff0000"}) == [
        {"gt": 200.0, "lte": 80.0, "color": "#ff0000"}
    ]


def test_normalize_color_rules_drops_junk():
    assert normalize_color_rules("不是 JSON") == []
    assert normalize_color_rules([{"color": "红色"}]) == []  # 没阈值
    assert normalize_color_rules([{"gt": 80}]) == []  # 没颜色
    assert normalize_color_rules(123) == []


def test_normalize_color_map_rejects_non_dict():
    assert normalize_color_map({"医疗": "红色"}) == {"医疗": "红色"}
    assert normalize_color_map('{"医疗":"红色"}') == {"医疗": "红色"}
    assert normalize_color_map("红色") == {}


def test_build_chart_option_color_rules_string_thresholds():
    """回归：gt 是字符串时曾抛 TypeError → 工具"执行失败" → 用户只收到道歉。"""
    items = [
        {"key": "a", "label": "a", "value": 50.0},
        {"key": "b", "label": "b", "value": 90.0},
        {"key": "c", "label": "c", "value": 230.0},
    ]
    opt = build_chart_option(
        "billingType", items, 370.0, "bar",
        {"colorRules": [{"gt": "200", "color": "红色"}, {"gt": "80", "color": "黄色"}]},
    )
    data = opt["series"][0]["data"]
    assert data[0] == 50.0  # 未命中规则 → 默认色
    assert data[1]["itemStyle"]["color"] == "#fac858"
    assert data[2]["itemStyle"]["color"] == "#ee6666"
    assert opt["visualMap"]["type"] == "piecewise"


def test_build_chart_option_color_rules_json_string():
    items = [{"key": "a", "label": "a", "value": 90.0}]
    opt = build_chart_option(
        "platform", items, 90.0, "bar",
        {"colorRules": '[{"gt":80,"color":"黄色"}]'},
    )
    assert opt["series"][0]["data"][0]["itemStyle"]["color"] == "#fac858"


def test_build_chart_option_pie_shape():
    items = [{"key": "INPUT", "label": "收入", "value": 100.0}, {"key": "OUTPUT", "label": "支出", "value": 50.0}]
    opt = build_chart_option("type", items, 150.0, "pie")
    assert opt["series"][0]["type"] == "pie"
    assert opt["series"][0]["data"][0] == {"name": "收入", "value": 100.0, "itemStyle": {"color": opt["series"][0]["data"][0]["itemStyle"]["color"]}}


def test_build_chart_option_day_forces_bar():
    items = [{"key": "01", "label": "1日", "value": 10.0}]
    opt = build_chart_option("day", items, 10.0, "pie")
    assert opt["series"][0]["type"] == "bar"


def test_schema_requires_dimension():
    tool = BillingStatsTool()
    schema = tool.build_tool_schema()
    assert schema["function"]["name"] == "queryBillingStats"
    assert schema["function"]["parameters"]["required"] == ["dimension"]
    enum = schema["function"]["parameters"]["properties"]["dimension"]["enum"]
    assert set(enum) == {"platform", "billingType", "month", "day", "type"}


def test_tool_is_match():
    tool = BillingStatsTool()
    assert tool.is_match("本月支出多少") is True
    assert tool.is_match("今天天气") is False
