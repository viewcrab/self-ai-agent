"""内存频率限制（对齐 nestjs src/common/guards/ai-rate-limit.guard.ts）。

每用户（按转发 user id）每分钟 10 次，5 分钟清理一次过期 key。
"""
import logging
import time

from fastapi import HTTPException

logger = logging.getLogger("aiapi.rate_limiter")

# 限流参数（对齐 AiRateLimitGuard）
MAX_REQUESTS = 10
WINDOW_SEC = 60
CLEANUP_SEC = 300

# key -> {"count": int, "reset_at": float}
_rate_store: dict[str, dict] = {}
_last_cleanup = 0.0


def _cleanup() -> None:
    global _last_cleanup
    now = time.time()
    if now - _last_cleanup < CLEANUP_SEC:
        return
    _last_cleanup = now
    expired = [k for k, v in _rate_store.items() if now >= v["reset_at"]]
    for k in expired:
        _rate_store.pop(k, None)


def check_rate_limit(key: str) -> None:
    """按 key 计数，超限抛 429。"""
    _cleanup()
    now = time.time()
    entry = _rate_store.get(key)
    if entry is None or now >= entry["reset_at"]:
        _rate_store[key] = {"count": 1, "reset_at": now + WINDOW_SEC}
        return
    entry["count"] += 1
    if entry["count"] > MAX_REQUESTS:
        logger.warning(
            "[RATE-LIMIT] key=%s count=%s/%s window=%sms — 已拒绝",
            key,
            entry["count"],
            MAX_REQUESTS,
            WINDOW_SEC * 1000,
        )
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
