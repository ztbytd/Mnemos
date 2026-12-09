"""管理员 API 路由

提供记忆管理和复核相关的管理接口:
- 创建反馈
- 查询反馈列表
- 查看记忆的源事件和上下文
- 查看冲突链路
- 处理反馈
"""

from typing import List, Optional, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import get_db_session, require_admin
from mnemos.storage.models import MemoryFeedback, StructuredMemory
from mnemos.storage.repositories import (
    MemoryFeedbackRepository,
    StructuredMemoryRepository,
)
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    SourceEventDetail,
    ConflictChainNode,
)

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


# ===== Request/Response Models =====


class CreateFeedbackRequest(BaseModel):
    """创建反馈请求"""

    memory_id: int = Field(..., description="记忆 ID")
    feedback_type: Literal["incorrect", "outdated", "conflict", "correct"] = Field(
        ..., description="反馈类型"
    )
    comment: Optional[str] = Field(None, description="反馈内容")
    reporter: Optional[str] = Field(None, description="报告者")


class FeedbackResponse(BaseModel):
    """反馈响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    memory_id: int
    memory_uuid: UUID
    memory_content: str
    memory_status: Literal["valid", "invalid"]
    tenant_id: str
    user_id: str
    feedback_type: Literal["incorrect", "outdated", "conflict", "correct"]
    comment: Optional[str]
    reporter: Optional[str]
    status: Literal["pending", "reviewed", "resolved"]
    resolution_note: Optional[str]
    resolved_by: Optional[str]
    created_at: str
    resolved_at: Optional[str]

def _to_feedback_response(
    feedback: MemoryFeedback, memory: StructuredMemory
) -> FeedbackResponse:
    """Assemble the review item with enough memory context for the admin UI."""
    return FeedbackResponse(
        id=feedback.id,
        memory_id=feedback.memory_id,
        memory_uuid=memory.memory_id,
        memory_content=memory.content,
        memory_status="valid" if memory.valid_to is None else "invalid",
        tenant_id=memory.tenant_id,
        user_id=memory.user_id,
        feedback_type=feedback.feedback_type,
        comment=feedback.comment,
        reporter=feedback.reporter,
        status=feedback.status,
        resolution_note=feedback.resolution_note,
        resolved_by=feedback.resolved_by,
        created_at=feedback.created_at.isoformat(),
        resolved_at=feedback.resolved_at.isoformat() if feedback.resolved_at else None,
    )


class UpdateFeedbackRequest(BaseModel):
    """更新反馈请求"""

    status: Literal["pending", "reviewed", "resolved"] = Field(..., description="新状态")
    resolution_note: Optional[str] = Field(None, description="处理备注")
    resolved_by: Optional[str] = Field(None, description="处理者")


class SourceEventResponse(BaseModel):
    """源事件响应"""

    event_id: str
    event_type: str
    content: dict
    context: Optional[List[dict]]
    created_at: str
    metadata: Optional[dict]


class MemorySourcesResponse(BaseModel):
    """记忆源事件响应"""

    memory_id: int
    memory_content: str
    memory_type: str
    confidence: float
    source_events: List[SourceEventResponse]


class ConflictChainNodeResponse(BaseModel):
    """冲突链节点响应"""

    memory_id: str
    content: str
    memory_type: str
    confidence: float
    valid_from: str
    valid_to: Optional[str]
    supersedes_id: Optional[int]
    superseded_by_id: Optional[int]
    created_at: str


class ConflictChainResponse(BaseModel):
    """冲突链路响应"""

    memory_id: int
    chain: List[ConflictChainNodeResponse]
    total_nodes: int


# ===== API Endpoints =====


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
async def create_feedback(
    request: CreateFeedbackRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """创建记忆反馈

    用户标记可疑记忆,触发人工复核流程

    Args:
        request: 创建反馈请求
        db: 数据库会话

    Returns:
        FeedbackResponse: 创建的反馈信息
    """
    # 验证记忆是否存在
    memory_repo = StructuredMemoryRepository(db)
    memory = await memory_repo.get_by_id_async(request.memory_id)

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    # 创建反馈
    feedback_repo = MemoryFeedbackRepository(db)
    feedback = await feedback_repo.create_async(
        memory_id=request.memory_id,
        feedback_type=request.feedback_type,
        comment=request.comment,
        reporter=request.reporter,
    )

    await db.commit()

    return _to_feedback_response(feedback, memory)


@router.get("/feedback", response_model=List[FeedbackResponse])
async def list_feedback(
    status: Optional[Literal["pending", "reviewed", "resolved"]] = Query(
        None, description="状态过滤"
    ),
    feedback_type: Optional[Literal["incorrect", "outdated", "conflict", "correct"]] = Query(
        None, description="反馈类型过滤"
    ),
    tenant_id: Optional[str] = Query(None, description="租户 ID 过滤"),
    user_id: Optional[str] = Query(None, description="用户 ID 过滤"),
    limit: int = Query(50, ge=1, le=100, description="返回数量限制"),
    offset: int = Query(0, ge=0, description="偏移量"),
    db: AsyncSession = Depends(get_db_session),
):
    """查询反馈列表

    管理员查看待处理的反馈

    Args:
        status: 状态过滤
        feedback_type: 反馈类型过滤
        limit: 返回数量限制
        offset: 偏移量
        db: 数据库会话

    Returns:
        List[FeedbackResponse]: 反馈列表
    """
    stmt = select(MemoryFeedback, StructuredMemory).join(
        StructuredMemory, StructuredMemory.id == MemoryFeedback.memory_id
    )
    if status:
        stmt = stmt.where(MemoryFeedback.status == status)
    if feedback_type:
        stmt = stmt.where(MemoryFeedback.feedback_type == feedback_type)
    if tenant_id:
        stmt = stmt.where(StructuredMemory.tenant_id == tenant_id)
    if user_id:
        stmt = stmt.where(StructuredMemory.user_id == user_id)
    stmt = (
        stmt.order_by(MemoryFeedback.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await db.execute(stmt)).all()
    return [_to_feedback_response(feedback, memory) for feedback, memory in rows]


@router.get("/feedback/{feedback_id}", response_model=FeedbackResponse)
async def get_feedback(
    feedback_id: int,
    db: AsyncSession = Depends(get_db_session),
):
    """查询单个反馈详情

    Args:
        feedback_id: 反馈 ID
        db: 数据库会话

    Returns:
        FeedbackResponse: 反馈信息
    """
    feedback_repo = MemoryFeedbackRepository(db)
    feedback = await feedback_repo.get_by_id_async(feedback_id)

    if not feedback:
        raise HTTPException(status_code=404, detail="Feedback not found")
    memory = await StructuredMemoryRepository(db).get_by_id_async(feedback.memory_id)
    if not memory:
        raise HTTPException(status_code=409, detail="Feedback memory no longer exists")
    return _to_feedback_response(feedback, memory)


@router.put("/feedback/{feedback_id}", response_model=FeedbackResponse)
async def update_feedback(
    feedback_id: int,
    request: UpdateFeedbackRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """更新反馈状态

    管理员处理反馈,标记状态并添加备注

    Args:
        feedback_id: 反馈 ID
        request: 更新反馈请求
        db: 数据库会话

    Returns:
        FeedbackResponse: 更新后的反馈信息
    """
    feedback_repo = MemoryFeedbackRepository(db)
    feedback = await feedback_repo.update_status_async(
        feedback_id=feedback_id,
        status=request.status,
        resolution_note=request.resolution_note,
        resolved_by=request.resolved_by,
    )

    if not feedback:
        raise HTTPException(status_code=404, detail="Feedback not found")

    await db.commit()
    memory = await StructuredMemoryRepository(db).get_by_id_async(feedback.memory_id)
    if not memory:
        raise HTTPException(status_code=409, detail="Feedback memory no longer exists")
    return _to_feedback_response(feedback, memory)


@router.get("/memories/{memory_id}/sources", response_model=MemorySourcesResponse)
async def get_memory_sources(
    memory_id: int,
    context_window: int = Query(2, ge=0, le=10, description="上下文窗口大小"),
    db: AsyncSession = Depends(get_db_session),
):
    """查看记忆的源事件和上下文

    管理员复核记忆时,查看原始对话上下文,判断抽取是否准确

    Args:
        memory_id: 记忆 ID
        context_window: 上下文窗口大小 (前后各取 N 条消息)
        db: 数据库会话

    Returns:
        MemorySourcesResponse: 记忆源事件信息
    """
    # 查询记忆
    memory_repo = StructuredMemoryRepository(db)
    memory = await memory_repo.get_by_id_async(memory_id)

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    # 获取源事件及上下文
    evidence_assembler = EvidenceAssembler(db)
    source_events = await evidence_assembler.get_source_events_with_context_async(
        event_ids=memory.source_event_ids,
        context_window=context_window,
        tenant_id=memory.tenant_id,
        user_id=memory.user_id,
        agent_id=memory.agent_id,
    )

    return MemorySourcesResponse(
        memory_id=memory.id,
        memory_content=memory.content,
        memory_type=memory.memory_type,
        confidence=memory.confidence,
        source_events=[
            SourceEventResponse(
                event_id=event.event_id,
                event_type=event.event_type,
                content=event.content,
                context=event.context,
                created_at=event.created_at.isoformat(),
                metadata=event.metadata,
            )
            for event in source_events
        ],
    )


@router.get("/memories/{memory_id}/trace", response_model=ConflictChainResponse)
async def get_memory_trace(
    memory_id: int,
    direction: Literal["forward", "backward", "both"] = Query(
        "both", description="追溯方向"
    ),
    db: AsyncSession = Depends(get_db_session),
):
    """查看记忆的冲突链路

    管理员复核记忆时,查看完整的冲突历史

    Args:
        memory_id: 记忆 ID
        direction: 追溯方向
            - forward: 这条记忆后来被什么替代了
            - backward: 这条记忆替代了什么
            - both: 完整链路
        db: 数据库会话

    Returns:
        ConflictChainResponse: 冲突链路信息
    """
    # 查询记忆
    memory_repo = StructuredMemoryRepository(db)
    memory = await memory_repo.get_by_id_async(memory_id)

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    # 追溯冲突链路
    evidence_assembler = EvidenceAssembler(db)
    chain_nodes = await evidence_assembler.trace_full_conflict_chain_async(
        memory=memory,
        direction=direction,
    )

    return ConflictChainResponse(
        memory_id=memory.id,
        chain=[
            ConflictChainNodeResponse(
                memory_id=node.memory_id,
                content=node.content,
                memory_type=node.memory_type,
                confidence=node.confidence,
                valid_from=node.valid_from.isoformat(),
                valid_to=node.valid_to.isoformat() if node.valid_to else None,
                supersedes_id=node.supersedes_id,
                superseded_by_id=node.superseded_by_id,
                created_at=node.created_at.isoformat(),
            )
            for node in chain_nodes
        ],
        total_nodes=len(chain_nodes),
    )
