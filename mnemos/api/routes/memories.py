"""记忆管理接口 - /api/v1/memories

面向治理面板,提供:
- 记忆列表 (含失效记忆,支持过滤/搜索/分页)
- 记忆详情 (按 UUID 查询)

关键设计: 列表/详情响应**同时返回 int 主键 id 与 UUID memory_id**,
前端持有二者后,下钻证据链/冲突链路 (admin 接口吃 int) 不再断链。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import get_db_session, require_admin
from mnemos.core.agent_scope import validate_agent_id
from mnemos.core.governance.rollback import RollbackService
from mnemos.core.retrieval.cache import invalidate_recall_cache
from mnemos.storage.models import GovernanceAudit, MemoryFeedback, StructuredMemory
from mnemos.storage.repositories.memory_feedback import MemoryFeedbackRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository

router = APIRouter(dependencies=[Depends(require_admin)])


# ===== Response Models =====


class MemoryListItem(BaseModel):
    """记忆列表项 (同时暴露 int id 与 UUID)"""

    id: int = Field(..., description="int 主键 (下钻 admin 接口用)")
    memory_id: UUID = Field(..., description="对外 UUID")
    tenant_id: str
    user_id: str
    agent_id: str = "default"
    content: str
    memory_type: str
    confidence: float
    status: str = Field(..., description="valid(生效中) | invalid(已失效)")
    valid_from: datetime
    valid_to: Optional[datetime] = None
    supersedes_id: Optional[int] = None
    superseded_by_id: Optional[int] = None
    recall_count: int = 0
    has_feedback: bool = False
    created_at: datetime

    model_config = {"from_attributes": True}


class MemoryListResponse(BaseModel):
    """记忆列表响应"""

    items: List[MemoryListItem]
    total: int
    limit: int
    offset: int


class RollbackRequest(BaseModel):
    """回滚请求"""

    operator: Optional[str] = Field(None, description="操作者")
    comment: Optional[str] = Field(None, description="备注")
    feedback_id: Optional[int] = Field(None, ge=1, description="同步关闭的反馈 ID")


class RollbackResponse(BaseModel):
    """回滚响应: 恢复的记忆 + 被失效的记忆"""

    restored: MemoryListItem
    invalidated: MemoryListItem


class InvalidateRequest(BaseModel):
    """手动失效请求"""

    reason: str = Field(..., description="失效原因")
    operator: Optional[str] = Field(None, description="操作者")
    feedback_id: Optional[int] = Field(None, ge=1, description="同步关闭的反馈 ID")


class CorrectRequest(BaseModel):
    """Human-reviewed replacement for a currently valid memory."""

    content: str = Field(..., min_length=1, max_length=1000, description="修正后的内容")
    memory_type: Optional[str] = Field(None, pattern="^(fact|preference|event|profile|goal)$")
    structured_data: Optional[Dict[str, Any]] = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    reason: str = Field(..., min_length=1, description="修正依据")
    operator: Optional[str] = None
    feedback_id: Optional[int] = Field(None, ge=1, description="同步关闭的反馈 ID")


class CorrectResponse(BaseModel):
    corrected: MemoryListItem
    invalidated: MemoryListItem
    vector_indexed: bool


class GovernanceAuditItem(BaseModel):
    id: int
    action: str
    operator: Optional[str]
    reason: Optional[str]
    before_state: Dict[str, Any]
    after_state: Dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


def _to_item(memory: StructuredMemory, has_feedback: bool) -> MemoryListItem:
    """ORM -> MemoryListItem, 派生 status 字段"""
    return MemoryListItem(
        id=memory.id,
        memory_id=memory.memory_id,
        tenant_id=memory.tenant_id,
        user_id=memory.user_id,
        agent_id=memory.agent_id,
        content=memory.content,
        memory_type=memory.memory_type,
        confidence=memory.confidence,
        status="valid" if memory.valid_to is None else "invalid",
        valid_from=memory.valid_from,
        valid_to=memory.valid_to,
        supersedes_id=memory.supersedes_id,
        superseded_by_id=memory.superseded_by_id,
        recall_count=memory.recall_count,
        has_feedback=has_feedback,
        created_at=memory.created_at,
    )


async def _feedback_id_set(db: AsyncSession, memory_int_ids: List[int]) -> set[int]:
    """批量查询哪些记忆有反馈 (一次 IN 查询, 避免 N+1)"""
    if not memory_int_ids:
        return set()
    stmt = (
        select(MemoryFeedback.memory_id)
        .where(MemoryFeedback.memory_id.in_(memory_int_ids))
        .distinct()
    )
    return {row[0] for row in (await db.execute(stmt)).all()}


async def _resolve_linked_feedback(
    db: AsyncSession,
    *,
    feedback_id: Optional[int],
    memory_id: int,
    resolution_note: str,
    operator: str,
) -> None:
    if feedback_id is None:
        return
    repo = MemoryFeedbackRepository(db)
    feedback = await repo.get_by_id_async(feedback_id)
    if feedback is None:
        raise ValueError(f"反馈不存在: id={feedback_id}")
    if feedback.memory_id != memory_id:
        raise ValueError("反馈与当前治理的记忆不匹配")
    await repo.update_status_async(
        feedback_id,
        "resolved",
        resolution_note=resolution_note,
        resolved_by=operator,
    )


# ===== Endpoints =====


@router.get("/memories", response_model=MemoryListResponse, tags=["Memories"])
async def list_memories(
    tenant_id: str = Query(..., description="租户 ID"),
    user_id: Optional[str] = Query(None, description="用户 ID"),
    agent_id: Optional[str] = Query(
        None, description="Agent ID 过滤；留空时治理面板显示全部 Agent"
    ),
    memory_type: Optional[str] = Query(None, description="记忆类型过滤"),
    status: Optional[str] = Query(
        None, description="状态过滤: valid | invalid | all(默认全部)"
    ),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0, description="最低置信度"),
    q: Optional[str] = Query(None, description="内容模糊搜索"),
    limit: int = Query(50, ge=1, le=200, description="每页数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
    order_by: str = Query(
        "created_at", description="排序: created_at | confidence | valid_from"
    ),
    db: AsyncSession = Depends(get_db_session),
) -> MemoryListResponse:
    """列出记忆 (含失效记忆), 支持过滤/搜索/分页

    治理面板地基: 失效记忆也返回 (status=invalid), 前端用删除线展示,
    直观体现"失效标记而非删除"。
    """
    repo = StructuredMemoryRepository(db)
    norm_status = None if status in (None, "all") else status
    if agent_id is not None:
        try:
            agent_id = validate_agent_id(agent_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    items, total = await repo.list_memories_async(
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type=memory_type,
        status=norm_status,
        min_confidence=min_confidence,
        q=q,
        limit=limit,
        offset=offset,
        order_by=order_by,
        agent_id=agent_id,
    )

    fb_ids = await _feedback_id_set(db, [m.id for m in items])

    return MemoryListResponse(
        items=[_to_item(m, m.id in fb_ids) for m in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/memories/{memory_uuid}", response_model=MemoryListItem, tags=["Memories"])
async def get_memory(
    memory_uuid: UUID,
    db: AsyncSession = Depends(get_db_session),
) -> MemoryListItem:
    """按 UUID 查询记忆详情 (返回含 int id, 供后续下钻)"""
    repo = StructuredMemoryRepository(db)
    memory = await repo.get_by_memory_id_async(memory_uuid)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    fb_ids = await _feedback_id_set(db, [memory.id])
    return _to_item(memory, memory.id in fb_ids)


@router.post(
    "/memories/{memory_id}/rollback",
    response_model=RollbackResponse,
    tags=["Memories"],
)
async def rollback_memory(
    memory_id: int,
    request: RollbackRequest,
    db: AsyncSession = Depends(get_db_session),
    admin: str = Depends(require_admin),
) -> RollbackResponse:
    """一键回滚: 撤销一次取代, 恢复旧记忆并失效新记忆 (体现"可回滚")"""
    service = RollbackService(db)
    try:
        result = await service.rollback_supersede_async(
            memory_id, operator=request.operator or admin
        )
        await _resolve_linked_feedback(
            db,
            feedback_id=request.feedback_id,
            memory_id=memory_id,
            resolution_note=request.comment or "已撤销错误的记忆取代关系",
            operator=request.operator or admin,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    await db.commit()
    await invalidate_recall_cache(result.restored.tenant_id, result.restored.user_id)
    fb_ids = await _feedback_id_set(db, [result.restored.id, result.invalidated.id])
    return RollbackResponse(
        restored=_to_item(result.restored, result.restored.id in fb_ids),
        invalidated=_to_item(result.invalidated, result.invalidated.id in fb_ids),
    )


@router.post(
    "/memories/{memory_id}/invalidate",
    response_model=MemoryListItem,
    tags=["Memories"],
)
async def invalidate_memory(
    memory_id: int,
    request: InvalidateRequest,
    db: AsyncSession = Depends(get_db_session),
    admin: str = Depends(require_admin),
) -> MemoryListItem:
    """人工手动失效一条记忆 (治理面板"标记失效")"""
    service = RollbackService(db)
    try:
        memory = await service.invalidate_async(
            memory_id, reason=request.reason, operator=request.operator or admin
        )
        await _resolve_linked_feedback(
            db,
            feedback_id=request.feedback_id,
            memory_id=memory_id,
            resolution_note=request.reason,
            operator=request.operator or admin,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    await db.commit()
    await invalidate_recall_cache(memory.tenant_id, memory.user_id)
    fb_ids = await _feedback_id_set(db, [memory.id])
    return _to_item(memory, memory.id in fb_ids)


@router.post(
    "/memories/{memory_id}/correct",
    response_model=CorrectResponse,
    tags=["Memories"],
)
async def correct_memory(
    memory_id: int,
    request: CorrectRequest,
    db: AsyncSession = Depends(get_db_session),
    admin: str = Depends(require_admin),
) -> CorrectResponse:
    """Create a traceable replacement and optionally close its review item."""
    service = RollbackService(db)
    operator = request.operator or admin
    try:
        result = await service.correct_async(
            memory_id,
            content=request.content,
            memory_type=request.memory_type,
            structured_data=request.structured_data,
            confidence=request.confidence,
            reason=request.reason,
            operator=operator,
        )
        await _resolve_linked_feedback(
            db,
            feedback_id=request.feedback_id,
            memory_id=memory_id,
            resolution_note=request.reason,
            operator=operator,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    await db.commit()
    await invalidate_recall_cache(result.corrected.tenant_id, result.corrected.user_id)
    fb_ids = await _feedback_id_set(
        db, [result.corrected.id, result.invalidated.id]
    )
    return CorrectResponse(
        corrected=_to_item(
            result.corrected, result.corrected.id in fb_ids
        ),
        invalidated=_to_item(
            result.invalidated, result.invalidated.id in fb_ids
        ),
        vector_indexed=result.vector_indexed,
    )


@router.get(
    "/memories/{memory_id}/audits",
    response_model=List[GovernanceAuditItem],
    tags=["Memories"],
)
async def list_memory_audits(
    memory_id: int,
    db: AsyncSession = Depends(get_db_session),
) -> List[GovernanceAuditItem]:
    """Return the immutable governance history for one memory."""
    stmt = (
        select(GovernanceAudit)
        .where(GovernanceAudit.memory_id == memory_id)
        .order_by(GovernanceAudit.created_at.desc())
    )
    audits = list((await db.execute(stmt)).scalars().all())
    return [GovernanceAuditItem.model_validate(item) for item in audits]
