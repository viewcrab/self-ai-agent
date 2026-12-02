"""依赖注入：用户信息来自 nestjs 转发头，aiapi 不再校验 JWT。

请求流：前端 → nestjs（JWT 鉴权）→ 携带 X-User-Id / X-User-Code / X-User-Mobile /
X-User-Enabled / X-Ai-Internal-Key 转发 → aiapi 信任这些头执行查询。

- get_current_user：解析转发头 + 校验内部密钥（配置了 AI_INTERNAL_KEY 时必须匹配）
- require_active_user：权限判断 —— 用户启用状态（enabled='Y' 才放行）
- rate_limit：每用户每分钟 10 次（core.rate_limiter）
"""
import logging
import secrets
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

from .. import config
from ..core.exceptions import InvalidInternalKeyError, UserDisabledError
from ..core.rate_limiter import check_rate_limit

logger = logging.getLogger("aiapi.api.deps")


@dataclass
class CurrentUser:
    """nestjs 转发的当前用户信息。"""

    id: str
    user_code: str | None = None
    mobile: str | None = None
    enabled: str | None = None  # 'Y'/'N'


def get_current_user(
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    x_user_code: str | None = Header(default=None, alias="X-User-Code"),
    x_user_mobile: str | None = Header(default=None, alias="X-User-Mobile"),
    x_user_enabled: str | None = Header(default=None, alias="X-User-Enabled"),
    x_ai_internal_key: str | None = Header(default=None, alias="X-Ai-Internal-Key"),
) -> CurrentUser:
    """解析转发头。配置了内部密钥时校验之，防止外部直接伪造用户头。"""
    if config.AI_INTERNAL_KEY:
        if not x_ai_internal_key or not secrets.compare_digest(
            x_ai_internal_key, config.AI_INTERNAL_KEY
        ):
            logger.warning("[auth] 内部密钥校验失败，拒绝转发请求")
            raise InvalidInternalKeyError()
    if not x_user_id:
        raise HTTPException(status_code=401, detail="缺少用户信息")
    return CurrentUser(
        id=x_user_id,
        user_code=x_user_code,
        mobile=x_user_mobile,
        enabled=x_user_enabled,
    )


def require_active_user(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """权限判断：用户启用状态 + 数据隔离。

    enabled 缺失视为放行（兼容不转发 enabled 的调用方）；显式非 'Y' → 403。
    数据隔离由查询层按 user.id 过滤完成。
    """
    if user.enabled is not None and user.enabled.strip().upper() not in ("Y", "1", "TRUE", "YES"):
        logger.warning("[auth] user=%s enabled=%s — 拒绝", user.id, user.enabled)
        raise UserDisabledError()
    return user


async def rate_limit(user: CurrentUser = Depends(get_current_user)) -> None:
    """每用户每分钟 10 次（key 用转发 user id）。"""
    check_rate_limit(f"user:{user.id}")
