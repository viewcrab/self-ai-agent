"""路由判断（对应 prompts/router.py 的路由规则，代码逻辑移植自 billing-stats.tool.ts KEYWORDS）。

规则：从最后一条 user 消息倒序，提取文本（兼容 v4 parts 与 v3 content），
命中任一 BILLING_KEYWORDS 子串即走账单统计工具流程；未命中 → 服务层返回"暂不支持"。
"""
from ..api.schemas import UIMessage


def extract_content(msg: UIMessage) -> str:
    """从消息中提取文本内容（兼容 v4 parts 数组与 v3 content 字符串）。"""
    if isinstance(msg.content, str) and msg.content:
        return msg.content
    if msg.parts:
        return "".join(p.text or "" for p in msg.parts if p.type == "text" and p.text)
    return ""


def extract_last_user_text(messages: list[UIMessage]) -> str:
    """从对话消息数组中抽取最后一条 user 消息纯文本（供 isMatch 匹配）。"""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role != "user":
            continue
        return extract_content(messages[i])
    return ""


def extract_user_texts(messages: list[UIMessage]) -> list[str]:
    """按时间顺序抽取所有 user 消息纯文本（供多轮追问的上下文路由使用）。"""
    return [extract_content(m) for m in messages if m.role == "user"]


# 账单统计意图关键字（与 billing-stats.tool.ts KEYWORDS 保持一致）
BILLING_KEYWORDS = [
    "账单", "统计", "平台", "分类", "金额", "花了多少", "消费",
    "柱状图", "图表", "占比", "汇总", "总和", "多少元",
    # 折线 / 趋势（多折线：一个分类一条线）
    "折线", "折线图", "趋势", "走势", "多折线", "每个分类", "各平台",
    "月份", "时间", "每月", "每年", "每月花费", "每年花费", "今年",
    "收入", "支出", "收支", "赚了", "花了",
    # 分布 / 结构 / 明细类
    "分布", "结构", "构成", "明细", "分类分布", "支出分布", "收入分布",
    "主要支出", "主要收入", "最高占比", "占比最高", "支出构成", "收入构成",
    # 按天 / 每日 / 每一天维度
    "每天", "每日", "按天", "每一天", "每天支出", "每天收入", "每天花费", "每日花费",
    "每日明细", "每日统计", "按天统计", "按日统计", "每天明细", "每天账单", "每日账单",
    "本月每天", "本月每日", "本月每一天", "本月按天", "本月每日明细", "本月每天支出",
    "每日支出", "每日收入", "每日账单", "每天的账单", "每日金额", "每天金额",
]


def is_billing_intent(text: str) -> bool:
    """单条文本命中任一关键字即匹配。"""
    return any(kw in text for kw in BILLING_KEYWORDS)


# ---- 颜色规则话术（"超过80黄色，超过200红色"）----
# 这类话术说的是「图上怎么标色」，本身不含统计维度与时间，单靠它画不出图。
# 单独出现时（尤其会话第一句）不能当成"不支持的功能"直接拒掉，要引导用户补条件。
_COLOR_WORDS = (
    "颜色", "黄色", "红色", "绿色", "蓝色", "紫色", "橙色", "粉色", "灰色",
    "标红", "标黄", "着色", "染色", "高亮",
)
_THRESHOLD_WORDS = (
    "超过", "超出", "大于", "小于", "高于", "低于", "以上", "以下",
)


def is_color_rule_intent(text: str) -> bool:
    """是否只是在描述颜色规则（缺统计条件，需要引导用户补上）。"""
    return any(w in text for w in _COLOR_WORDS) and any(w in text for w in _THRESHOLD_WORDS)
