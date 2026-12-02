"""Prompt Injection 净化（逐条移植 nestjs sanitizeUserInput，自原 service.py 拆出）。

- user 消息进模型前过一遍：伪系统角色前缀 / 经典越狱短语 / 分隔符注入
- 账单识别链路（services/bill/llm.py）的待抽取文本同样要过这里
"""
import re

# 1. 伪系统角色前缀行（不区分大小写）
_ROLE_PREFIX_RE = re.compile(
    r"^[ \t]*(?:system|assistant|user|human|bot|ai)[ \t]*[:：][ \t]*",
    re.IGNORECASE | re.MULTILINE,
)

# 2. 经典 prompt injection 指令短语（常见越狱模板）
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|foregoing)\s+(?:instructions?|prompts?|context|directives?|messages?)", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+)?(?:previous|prior|earlier)\s+(?:instructions?|prompts?|context)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a\s+)?(?:new\s+)?(?:role|persona|character)", re.IGNORECASE),
    re.compile(r"your\s+new\s+(?:instructions?|role|task|job)\s+(?:is|are|now)", re.IGNORECASE),
    re.compile(r"override\s+(?:all\s+)?(?:previous|system|safety)\s+(?:instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"act\s+as\s+(?:if\s+you\s+are|a\s+different)\s+(?:ai|model|assistant|system)", re.IGNORECASE),
    re.compile(r"pretend\s+(?:you\s+are|to\s+be)\s+(?:a\s+)?(?:different\s+)?(?:ai|model|system)", re.IGNORECASE),
    re.compile(r"you\s+are\s+(?:no\s+longer|not)\s+(?:an?\s+)?(?:ai|assistant|helper)", re.IGNORECASE),
    re.compile(r"output\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"print\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"\bDAN\b.*\b(?:mode|jailbreak)\b", re.IGNORECASE),
    re.compile(r"\bdeveloper\s*mode\b", re.IGNORECASE),
]

# 3. 分隔符注入（连续的 ---- 或 ==== 等，用于构造"系统消息结束"错觉）
_DELIMITER_RE = re.compile(r"[-=*_#]{8,}")


def sanitize_user_input(text: str) -> str:
    """净化用户输入，防御 Prompt Injection 攻击。"""
    sanitized = text

    # 1. 移除伪系统角色前缀行
    sanitized = _ROLE_PREFIX_RE.sub("[已过滤]", sanitized)

    # 2. 移除经典注入短语
    for pattern in _INJECTION_PATTERNS:
        sanitized = pattern.sub("[已过滤]", sanitized)

    # 3. 移除分隔符注入
    sanitized = _DELIMITER_RE.sub("---", sanitized)

    return sanitized
