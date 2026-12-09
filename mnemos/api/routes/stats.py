"""统计接口 - /api/v1/stats

面向运维面板与毕设"系统测试"章节:
- 记忆统计 (总数/有效/失效/类型分布/冲突率)
- 反馈统计 (按状态/类型)
- 事件计数

注: 租户/用户管理已迁移到 mnemos/api/routes/tenants.py
(GET /tenants 现为正式租户列表, 含 api_key 等管理字段)
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import get_db_session, require_admin
from mnemos.storage.models import MemoryFeedback, RawEvent, StructuredMemory
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository

router = APIRouter(dependencies=[Depends(require_admin)])


class StatsResponse(BaseModel):
    """统计响应"""

    memories: Dict[str, Any]
    feedback: Dict[str, Any]
    events: Dict[str, Any]


@router.get("/stats", response_model=StatsResponse, tags=["Stats"])
async def get_stats(
    tenant_id: str = Query(..., description="租户 ID"),
    user_id: Optional[str] = Query(None, description="用户 ID"),
    db: AsyncSession = Depends(get_db_session),
) -> StatsResponse:
    """聚合统计: 记忆 / 反馈 / 事件"""
    repo = StructuredMemoryRepository(db)
    memories = await repo.stats_async(tenant_id=tenant_id, user_id=user_id)

    # 反馈统计 (join structured_memories 以按 tenant/user 过滤)
    fb_conditions = [StructuredMemory.tenant_id == tenant_id]
    if user_id:
        fb_conditions.append(StructuredMemory.user_id == user_id)

    fb_status_stmt = (
        select(MemoryFeedback.status, func.count())
        .join(StructuredMemory, MemoryFeedback.memory_id == StructuredMemory.id)
        .where(*fb_conditions)
        .group_by(MemoryFeedback.status)
    )
    by_status = {row[0]: row[1] for row in (await db.execute(fb_status_stmt)).all()}

    fb_type_stmt = (
        select(MemoryFeedback.feedback_type, func.count())
        .join(StructuredMemory, MemoryFeedback.memory_id == StructuredMemory.id)
        .where(*fb_conditions)
        .group_by(MemoryFeedback.feedback_type)
    )
    by_type = {row[0]: row[1] for row in (await db.execute(fb_type_stmt)).all()}

    # 事件计数
    ev_conditions = [RawEvent.tenant_id == tenant_id]
    if user_id:
        ev_conditions.append(RawEvent.user_id == user_id)
    ev_total = (
        await db.execute(
            select(func.count()).select_from(RawEvent).where(*ev_conditions)
        )
    ).scalar_one()

    return StatsResponse(
        memories=memories,
        feedback={
            "total": sum(by_status.values()),
            "by_status": by_status,
            "by_type": by_type,
        },
        events={"total": ev_total},
    )
