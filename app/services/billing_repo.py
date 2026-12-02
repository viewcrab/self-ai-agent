"""Billing 数据访问层（PyMySQL 同步 + FastAPI 线程池包装）。

- 连接/通用查询（原 db.py）
- query_billing_stats：账单统计聚合查询（维度分组表达式走白名单，杜绝注入）
- fetch_quick_code_labels：平台/分类 label 映射

注意：PyMySQL 使用 %s 占位符 + 客户端 % 格式化，SQL 里字面 % 必须写成 %%。
"""
import asyncio
import logging

import pymysql
from fastapi.concurrency import run_in_threadpool

from .. import config
from ..core.logger import get_logger

logger = get_logger("aiapi.billing_repo")

# 维度 → SQL 分组表达式白名单。
# ⚠️ 数据库列名以 billing 实体为准：userId→user_id、billingTime→billing_time（其余同属性名）。
# ⚠️ PyMySQL 客户端 % 格式化：字面 % 写成 %%。
DIMENSION_GROUP_EXPR = {
    "platform": "billing.platform",
    "billingType": "billing.billingType",
    "month": "FROM_UNIXTIME(billing.billing_time, '%%Y-%%m')",
    "day": "FROM_UNIXTIME(billing.billing_time, '%%d')",
    "type": "billing.type",
}

# 单次统计返回的最大分组数（防止超大结果集撑爆 AI 上下文）
MAX_GROUPS = 200
# 单次查询超时时间（秒），防止慢 SQL 阻塞 AI 响应
QUERY_TIMEOUT = 5.0


def _connect() -> pymysql.Connection:
    return pymysql.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        user=config.DB_USERNAME,
        password=config.DB_PASSWORD,
        database=config.DB_DATABASE,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True,
    )


def query(sql: str, params: tuple = ()) -> list[dict]:
    """只读查询（同步），返回 list[dict]。"""
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())
    finally:
        conn.close()


async def query_async(sql: str, params: tuple = ()) -> list[dict]:
    return await run_in_threadpool(query, sql, params)


async def query_billing_stats(
    *,
    group_expr: str,
    user_id: str,
    type_filter: str | None = None,
    start_sec: int | None = None,
    end_sec: int | None = None,
    skip_empty_check: bool = False,
    order_by: str = "sumValue DESC",
) -> list[dict]:
    """账单统计聚合查询：按分组表达式对金额 SUM，按 user_id 强制过滤。

    返回 [{key, sumValue}]。
    """
    where_parts = ["billing.enabled = %s", f"{group_expr} IS NOT NULL"]
    params: list = ["Y"]
    # month/day/type 维度（dateRange/year 过滤）跳过空串检查，保证「没有找到数据」分支可用
    if not skip_empty_check:
        where_parts.append(f"{group_expr} != ''")
    if type_filter:
        where_parts.append("billing.type = %s")
        params.append(type_filter)
    if start_sec is not None and end_sec is not None:
        where_parts.append("billing.billing_time >= %s AND billing.billing_time < %s")
        params.append(start_sec)
        params.append(end_sec)
    # userId 必须始终限定到当前用户（数据隔离）
    where_parts.append("billing.user_id = %s")
    params.append(user_id)

    sql = (
        f"SELECT {group_expr} AS `key`, SUM(billing.value) AS sumValue "
        f"FROM billing billing "
        f"WHERE {' AND '.join(where_parts)} "
        f"GROUP BY {group_expr} "
        f"ORDER BY {order_by} "
        f"LIMIT {MAX_GROUPS}"
    )

    try:
        return await asyncio.wait_for(query_async(sql, tuple(params)), timeout=QUERY_TIMEOUT)
    except asyncio.TimeoutError:
        raise RuntimeError("billingStats 查询超时(5000ms)")


# 多系列（多折线）单次返回的最大分组数：时间点数 × 系列数
MAX_GROUPS_MULTI = 2000


async def query_billing_stats_multi(
    *,
    x_expr: str,
    series_expr: str,
    user_id: str,
    type_filter: str | None = None,
    start_sec: int | None = None,
    end_sec: int | None = None,
    join_category: bool = False,
) -> list[dict]:
    """多系列统计：按「时间维度 × 拆分维度」双分组 SUM(value)。

    返回 [{key, seriesKey, sumValue}]，key=横轴（日/月），seriesKey=每条折线的类目。

    `join_category=True` 时 JOIN billing_category —— 新账单的分类只写在
    billing_category_id 上，旧的 billingType 列是空串；按旧列拆分会把新账单全丢掉。
    """
    where_parts = [
        "billing.enabled = %s",
        f"{x_expr} IS NOT NULL",
        f"{x_expr} != ''",
        f"{series_expr} IS NOT NULL",
        f"{series_expr} != ''",
    ]
    params: list = ["Y"]
    if type_filter:
        where_parts.append("billing.type = %s")
        params.append(type_filter)
    if start_sec is not None and end_sec is not None:
        where_parts.append("billing.billing_time >= %s AND billing.billing_time < %s")
        params.append(start_sec)
        params.append(end_sec)
    # userId 必须始终限定到当前用户（数据隔离）
    where_parts.append("billing.user_id = %s")
    params.append(user_id)

    join = (
        "LEFT JOIN billing_category category ON category.id = billing.billing_category_id"
        if join_category
        else ""
    )

    sql = (
        f"SELECT {x_expr} AS `key`, {series_expr} AS seriesKey, "
        f"SUM(billing.value) AS sumValue "
        f"FROM billing billing {join} "
        f"WHERE {' AND '.join(where_parts)} "
        f"GROUP BY {x_expr}, {series_expr} "
        f"ORDER BY {x_expr} ASC, sumValue DESC "
        f"LIMIT {MAX_GROUPS_MULTI}"
    )

    try:
        return await asyncio.wait_for(query_async(sql, tuple(params)), timeout=QUERY_TIMEOUT)
    except asyncio.TimeoutError:
        raise RuntimeError("billingStats 多系列查询超时(5000ms)")


async def fetch_quick_code_labels(group_code: str) -> dict[str, str]:
    """查 quick_code 的 value→label 映射（PLATFORM / BILLING_TYPE）。"""
    rows = await query_async(
        "SELECT value, label FROM quick_code WHERE group_code = %s ORDER BY id ASC",
        (group_code,),
    )
    return {c["value"]: c["label"] for c in rows}
