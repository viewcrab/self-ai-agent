"""路由判断单测：消息文本抽取 + 关键字意图匹配。"""
from app.agent.router import (
    BILLING_KEYWORDS,
    extract_content,
    extract_last_user_text,
    extract_user_texts,
    is_billing_intent,
    is_color_rule_intent,
)
from app.api.schemas import UIMessage


def _v4_msg(role: str, text: str) -> UIMessage:
    return UIMessage(role=role, parts=[{"type": "text", "text": text}])


def test_extract_content_v4_parts():
    msg = UIMessage(role="user", parts=[{"type": "text", "text": "本月"}, {"type": "text", "text": "支出"}])
    assert extract_content(msg) == "本月支出"


def test_extract_content_v4_ignores_non_text_parts():
    msg = UIMessage(role="user", parts=[{"type": "image", "text": "x"}, {"type": "text", "text": "统计"}])
    assert extract_content(msg) == "统计"


def test_extract_content_v3_content():
    msg = UIMessage(role="user", content="按平台统计账单")
    assert extract_content(msg) == "按平台统计账单"


def test_extract_last_user_text_backward_scan():
    messages = [
        _v4_msg("user", "旧消息"),
        _v4_msg("assistant", "好的"),
        _v4_msg("user", "本月支出"),
    ]
    assert extract_last_user_text(messages) == "本月支出"


def test_extract_last_user_text_no_user():
    messages = [_v4_msg("assistant", "hi")]
    assert extract_last_user_text(messages) == ""


def test_extract_user_texts_keeps_order_and_skips_non_user():
    messages = [
        _v4_msg("user", "本月支出"),
        _v4_msg("assistant", "好的"),
        _v4_msg("user", "超过80黄色"),
    ]
    assert extract_user_texts(messages) == ["本月支出", "超过80黄色"]


def test_is_billing_intent_hit():
    assert is_billing_intent("这个月花了多少钱") is True
    assert is_billing_intent("按平台统计一下") is True


def test_is_billing_intent_miss():
    assert is_billing_intent("今天天气怎么样") is False
    assert is_billing_intent("帮我写首诗") is False


def test_is_color_rule_intent_hit():
    assert is_color_rule_intent("超出80黄色，超出200红色") is True
    assert is_color_rule_intent("超过500的标红") is True


def test_is_color_rule_intent_miss():
    # 只有颜色没阈值 / 只有阈值没颜色 / 普通问句，都不算
    assert is_color_rule_intent("用红色柱状图") is False
    assert is_color_rule_intent("今天天气怎么样") is False
    assert is_color_rule_intent("本月支出超过100") is False


def test_keywords_non_empty():
    assert len(BILLING_KEYWORDS) > 10
    for kw in ("账单", "统计", "平台", "支出", "收入"):
        assert kw in BILLING_KEYWORDS
