"""Billing 表结构描述（轻量 dataclass，仅供类型提示；查询层仍返回 dict）。

对应 nestjs src/modules/billing/billing.entity.ts。
注意：数据库列为 snake_case（user_id/billing_time），此处用 Python 惯例字段名。
"""
from dataclasses import dataclass


@dataclass
class Billing:
    id: str
    user_id: str
    platform: str | None = None          # 平台
    billing_type: str | None = None      # 账单分类
    type: str | None = None              # INPUT=收入 / OUTPUT=支出
    value: float = 0.0
    billing_time: int = 0                # 秒级时间戳
    enabled: str = "Y"
    remark: str | None = None
    create_time: int | None = None
    update_time: int | None = None
