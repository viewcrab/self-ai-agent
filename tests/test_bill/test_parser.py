"""账单文本解析器测试。

解析器是「拍照识别 / 语音记账」的质量闸门：
它认错金额 → 用户记错账；它认错分类 → 用户要改两下。
所以这里按**真实会遇到的文本**写用例（微信/支付宝截图、小票、口述），
不用编造的规整串。

（逐条移植自 nestjs 的 bill-text-parser.spec.ts —— 那份的 23 个用例就是
这份移植的行为契约，两边任何一边改语义都必须同步改另一边的用例。）
"""
import json
from datetime import datetime

from app.services.bill.parser import CategoryRef, normalize_text, parse_bill_text

# 「现在」固定住：否则「昨天」这类相对日期会让断言随运行日期漂移
NOW = datetime(2026, 9, 20, 21, 30, 0)  # 2026-09-20 21:30

CATEGORIES = [
    CategoryRef(id="sys-food", name="餐饮"),
    CategoryRef(id="sys-traffic", name="交通"),
    CategoryRef(id="sys-shopping", name="购物"),
    CategoryRef(id="my-pet", name="宠物"),
]

# 微信/支付宝付款截图的典型版面
WECHAT_PAY = "\n".join(
    [
        "微信支付",
        "¥128.50",
        "付款成功",
        "收款方：永辉超市",
        "交易时间：2026-09-19 18:32:10",
    ]
)


# ---- 金额 ----


def test_wechat_screenshot_amount_desc_date():
    """微信付款截图：取 ¥ 金额、备注取收款方、时间取交易时间"""
    r = parse_bill_text(WECHAT_PAY, CATEGORIES, NOW)

    assert r.amount == 128.5
    assert r.type == "OUTPUT"
    assert r.desc == "永辉超市"
    # 2026-09-19，时分秒沿用「现在」
    assert datetime.fromtimestamp(r.billing_time).day == 19
    assert datetime.fromtimestamp(r.billing_time).month == 9


def test_paid_beats_total():
    """小票上「实付」优先于「合计」（用了优惠券时合计不是实付）"""
    text = "合计 128.50\n优惠 -8.50\n实付 120.00"
    assert parse_bill_text(text, CATEGORIES, NOW).amount == 120


def test_thousands_separator_and_fullwidth_digits():
    """认千分位与全角数字"""
    assert parse_bill_text("订单金额：1,280.00", CATEGORIES, NOW).amount == 1280
    assert parse_bill_text("金额：１２８．５０元", CATEGORIES, NOW).amount == 128.5


def test_excludes_time_date_order_no():
    """把时间/日期/订单号排除在金额之外"""
    text = "交易时间 12:30 日期 2026-09-20 订单号 2026092012345678"
    assert parse_bill_text(text, CATEGORIES, NOW).amount is None


def test_no_marked_number_no_guess():
    """没有带标记的数字时不猜金额"""
    r = parse_bill_text("今天天气不错", CATEGORIES, NOW)
    assert r.amount is None
    assert "没识别出金额，请手动填写" in r.warnings
    assert r.confidence == "low"


# ---- 语音口述 ----


def test_voice_cn_number_with_unit():
    """中文数词 + 块：昨天买菜三十五块"""
    r = parse_bill_text("昨天买菜三十五块", CATEGORIES, NOW)

    assert r.amount == 35
    assert r.type == "OUTPUT"
    assert datetime.fromtimestamp(r.billing_time).day == 19
    assert r.category_name == "餐饮"
    assert r.confidence == "high"


def test_voice_composite_amount_with_mao():
    """带毛的复合金额：三十五块五毛"""
    assert parse_bill_text("买水果三十五块五毛", CATEGORIES, NOW).amount == 35.5


def test_normalize_cn_number_only_in_money_context():
    """中文数词只在钱语境里转换（「两个人」不动）"""
    assert normalize_text("这里一共两个人") == "这里一共两个人"
    assert normalize_text("一共三十五元") == "一共35元"


def test_normalize_fullwidth_digits_not_codepoint():
    """全角数字归一化：早期 JS 版写成 String(码位)，会得到 495056 并被当成金额"""
    assert normalize_text("１２８") == "128"
    assert normalize_text("金额：１２８．５０元") == "金额:128.50元"


def test_voice_income_salary():
    """收入口述：收到工资八千"""
    r = parse_bill_text("收到工资八千块", CATEGORIES, NOW)
    assert r.amount == 8000
    assert r.type == "INPUT"


# ---- 收支方向 ----


def test_payee_label_does_not_flip_to_income():
    """「收款方」不能把支出误判成收入"""
    # 微信付款截图里一定有「收款方」，裸词「收款」不能当收入信号
    assert parse_bill_text(WECHAT_PAY, CATEGORIES, NOW).type == "OUTPUT"


def test_income_words():
    """收款成功 / 退款 判为收入"""
    assert (
        parse_bill_text("收款成功 ¥200.00 收款方：张三", CATEGORIES, NOW).type
        == "INPUT"
    )
    assert parse_bill_text("退款 ¥58.00 已到账", CATEGORIES, NOW).type == "INPUT"


def test_output_wins_on_conflict():
    """收入词与支出强信号同时出现时按支出（并标记冲突，留给 LLM 兜底判断）"""
    r = parse_bill_text("付款成功 退款说明 合计 30.00", CATEGORIES, NOW)
    assert r.type == "OUTPUT"
    assert r.direction_conflict is True


def test_no_direction_word_is_not_conflict():
    """完全没出现方向词的语音不算冲突（否则每笔都要多花一次 LLM 调用）"""
    assert parse_bill_text("买菜三十五块", CATEGORIES, NOW).direction_conflict is False


# ---- 日期 ----


def test_relative_dates():
    """相对日期：今天 / 昨天 / 前天"""
    def day(text: str) -> int:
        ts = parse_bill_text(text, CATEGORIES, NOW).billing_time
        return datetime.fromtimestamp(ts).day

    assert day("今天买菜 30元") == 20
    assert day("昨天买菜 30元") == 19
    assert day("前天买菜 30元") == 18


def test_short_date_fills_current_year():
    """短日期补当年：9月20日"""
    r = parse_bill_text("9月20日 支出 35.00 合计 35.00", CATEGORIES, NOW)
    d = datetime.fromtimestamp(r.billing_time)
    assert d.year == 2026
    assert d.month == 9
    assert d.day == 20


def test_date_label_wins_over_printed_time():
    """日期标签附近优先（避开小票上的打印时间干扰）"""
    text = "打印时间 2026-01-01\n消费时间 2026-09-19\n合计 20.00"
    d = datetime.fromtimestamp(parse_bill_text(text, CATEGORIES, NOW).billing_time)
    assert d.month == 9
    assert d.day == 19


def test_invalid_date_falls_back_to_today():
    """乱日期不崩，退回今天"""
    r = parse_bill_text("2026-13-45 买菜 30元", CATEGORIES, NOW)
    assert datetime.fromtimestamp(r.billing_time).day == 20


# ---- 分类 ----


def test_category_keywords_match_user_table():
    """关键词命中用户分类表"""
    assert parse_bill_text("滴滴打车 28.00元", CATEGORIES, NOW).category_name == "交通"
    assert parse_bill_text("永辉超市 ¥88.00", CATEGORIES, NOW).category_name == "购物"


def test_custom_category_by_name_mention():
    """自定义分类靠「分类名出现在文本里」兜底"""
    assert (
        parse_bill_text("宠物医院 挂号 260元", CATEGORIES, NOW).category_name == "宠物"
    )


def test_keyword_hit_but_no_matching_category():
    """关键词命中但用户没有对应分类 → 不猜，留空并提示"""
    only = [CategoryRef(id="sys-food", name="餐饮")]
    r = parse_bill_text("滴滴打车 28.00元", only, NOW)

    assert r.category_id is None
    assert r.category_name is None
    assert "没能匹配到分类，请自行选择" in r.warnings
    assert r.confidence == "low"


def test_empty_categories_does_not_crash():
    """没有分类表时不崩"""
    assert parse_bill_text("买菜 30元", [], NOW).category_id is None


# ---- 其他 ----


def test_merchant_label_value_on_next_line():
    """备注标签取到值为止，值在下一行也能取到"""
    assert (
        parse_bill_text("商户名称\n永辉超市\n合计 88.00", CATEGORIES, NOW).desc
        == "永辉超市"
    )


def test_empty_text_does_not_raise():
    """空文本不抛异常"""
    r = parse_bill_text("", CATEGORIES, NOW)
    assert r.amount is None
    assert r.billing_time == int(NOW.timestamp())
    assert len(r.warnings) == 2


def test_does_not_mutate_caller_text():
    """不改写调用方传进来的原文（解析在副本上做）"""
    raw = "买菜三十五块"
    parse_bill_text(raw, CATEGORIES, NOW)
    assert raw == "买菜三十五块"


def test_none_text_is_tolerated():
    """None 也不能崩（上游可能是空转写）"""
    r = parse_bill_text(None, CATEGORIES, NOW)
    assert r.amount is None
    assert r.billing_time == int(NOW.timestamp())


def test_result_is_json_serializable():
    """解析结果要能直接进 FastAPI 的响应模型"""
    r = parse_bill_text(WECHAT_PAY, CATEGORIES, NOW)
    assert json.loads(json.dumps(r.amount)) == 128.5
