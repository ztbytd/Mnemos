"""记忆增强对话接口 - POST /api/v1/chat

默认流程: 召回记忆 -> 拼进 prompt -> LLM 生成 -> 写回 -> 提交后异步抽取。
use_memory 开关支持"记忆开/关"A/B 对比演示。
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import StreamingResponse

from mnemos.api.dependencies import (
    assert_tenant_access,
    get_authenticated_tenant,
    get_db_session,
)
from mnemos.api.models import OriginalSourceEvent, OriginalSourceSpan
from mnemos.config.settings import settings
from mnemos.core.agent_scope import DEFAULT_AGENT_ID, validate_agent_id
from mnemos.core.chat.service import (
    DEFAULT_CHAT_RECALL_LIMIT,
    ChatService,
    ModelNotConfiguredError,
)
from mnemos.storage.models import Tenant
from mnemos.storage.repositories.extraction_queue import ExtractionQueueRepository
from mnemos.storage.repositories.raw_events import RawEventRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.tasks.extraction import enqueue_extraction_task

logger = logging.getLogger(__name__)

router = APIRouter()
MemoryProcessingStatus = Literal[
    "pending", "processing", "completed", "retracted", "failed", "skipped"
]


# ===== Request / Response Models =====


class ChatTurn(BaseModel):
    """历史对话轮次"""

    role: str = Field(..., description="user | assistant")
    text: str = Field(..., description="消息内容")


class ChatRequest(BaseModel):
    """对话请求"""

    tenant_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, description="用户消息")
    agent_id: str = Field(DEFAULT_AGENT_ID, max_length=128)
    session_id: str | None = Field(None, max_length=128)
    use_memory: bool = Field(True, description="是否启用记忆 (A/B 对比开关)")
    write_back: bool = Field(True, description="是否把本轮消息写回 L0")
    recall_limit: int = Field(
        DEFAULT_CHAT_RECALL_LIMIT, ge=1, le=50,
        description="关联扩展的候选宽度；最终证据按完整关系组交付",
    )
    min_confidence: float | None = Field(None, ge=0.0, le=1.0)
    history: list[ChatTurn] | None = Field(None, description="前端维护的短期上下文")

    model_config = {"extra": "forbid"}

    @field_validator("agent_id")
    @classmethod
    def validate_agent(cls, value: str) -> str:
        return validate_agent_id(value)


class RecalledMemory(BaseModel):
    """本轮召回的记忆 (透明化侧栏)"""

    id: int
    memory_id: str
    content: str
    memory_type: str
    confidence: float
    agent_id: str = DEFAULT_AGENT_ID
    valid_to: datetime | None = None
    fact_time_scope: str | None = None
    fact_valid_from: datetime | None = None
    fact_valid_to: datetime | None = None
    assertion_status: str | None = None
    event_time_from: datetime | None = None
    event_time_to: datetime | None = None
    recall_score: float | None = None
    support_status: Literal["selected", "partial", "contradicted"] = "selected"
    source_event_ids: list[UUID] = Field(default_factory=list)
    source_events: list[OriginalSourceEvent] = Field(default_factory=list)
    source_spans: list[OriginalSourceSpan] = Field(default_factory=list)
    evidence_role: Literal["answer", "bridge", "partial", "contradiction", "unknown"] = "unknown"


class ExtractedMemory(BaseModel):
    """本轮新抽取的记忆"""

    id: int
    memory_id: str
    content: str
    memory_type: str
    confidence: float
    agent_id: str = DEFAULT_AGENT_ID
    fact_time_scope: str | None = None
    fact_valid_from: datetime | None = None
    fact_valid_to: datetime | None = None
    assertion_status: str | None = None
    event_time_from: datetime | None = None
    event_time_to: datetime | None = None


class LatencyBreakdown(BaseModel):
    recall: float
    llm: float
    total: float


class ChatResponse(BaseModel):
    """对话响应"""

    reply: str
    agent_id: str = DEFAULT_AGENT_ID
    used_memory: bool
    recalled_memories: list[RecalledMemory]
    injected_prompt_preview: str
    write_event_id: str | None = None
    extracted_memories: list[ExtractedMemory] | None = None
    extraction_queued: bool = False
    memory_status: MemoryProcessingStatus | None = None
    latency_ms: LatencyBreakdown
    token_usage: dict[str, int] | None = None
    citation_repair_usage: dict[str, int] | None = None
    citation_repair_applied: bool = False
    citation_repair_diagnostic: dict[str, Any] | None = None
    answer_citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_diagnostic: dict[str, Any] | None = None


class MemoryStatusResponse(BaseModel):
    """Frontend-safe extraction state for one user message event."""

    event_id: UUID
    agent_id: str = DEFAULT_AGENT_ID
    status: MemoryProcessingStatus
    memory_count: int
    retracted_count: int = 0
    memories: list[ExtractedMemory]
    message: str


# ===== Endpoint =====


async def _commit_and_dispatch(
    *,
    db: AsyncSession,
    write_event_id: str,
    tenant_id: str,
    user_id: str,
    extraction_queued: bool,
    memory_status: str | None,
) -> None:
    """Commit user-visible work before best-effort immediate publication."""
    await db.commit()
    if extraction_queued and memory_status == "pending" and not settings.testing:
        try:
            await run_in_threadpool(
                enqueue_extraction_task,
                write_event_id,
                tenant_id,
                user_id,
            )
        except Exception:
            logger.exception(
                "Chat extraction dispatch failed; pending task retained: event_id=%s",
                write_event_id,
            )


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="记忆增强对话",
    tags=["Chat"],
)
async def chat(
    request: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    tenant: Annotated[Tenant | None, Depends(get_authenticated_tenant)],
) -> dict[str, Any]:
    """记忆增强对话代理"""
    assert_tenant_access(request.tenant_id, tenant)
    try:
        service = ChatService(db)
        result = await service.chat_async(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            message=request.message,
            agent_id=request.agent_id,
            session_id=request.session_id,
            use_memory=request.use_memory,
            write_back=request.write_back,
            recall_limit=request.recall_limit,
            min_confidence=request.min_confidence,
            history=[t.model_dump() for t in request.history] if request.history else None,
        )

        write_event_id = result.get("write_event_id")
        if write_event_id is not None:
            # The Worker must never race an uncommitted L0/queue transaction.
            await _commit_and_dispatch(
                db=db,
                write_event_id=write_event_id,
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                extraction_queued=result.get("extraction_queued", False),
                memory_status=result.get("memory_status"),
            )
        return result
    except ModelNotConfiguredError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "ModelNotConfigured", "message": str(e)},
        ) from e
    except Exception as e:
        logger.error(f"Chat failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "ChatError", "message": str(e)},
        ) from e


def _sse(event: str, payload: dict[str, Any]) -> str:
    """Encode one named JSON Server-Sent Event."""
    data = json.dumps(
        jsonable_encoder(payload),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {data}\n\n"


async def _chat_event_stream(
    *,
    request: ChatRequest,
    db: AsyncSession,
    service: ChatService,
) -> AsyncIterator[str]:
    """Run one stream; assistant L0 is committed only before the done event."""
    context = None
    try:
        context = await service.prepare_stream_async(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            message=request.message,
            agent_id=request.agent_id,
            session_id=request.session_id,
            use_memory=request.use_memory,
            write_back=request.write_back,
            recall_limit=request.recall_limit,
            min_confidence=request.min_confidence,
            history=[turn.model_dump() for turn in request.history] if request.history else None,
        )

        if context.write_event_id is not None:
            await _commit_and_dispatch(
                db=db,
                write_event_id=context.write_event_id,
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                extraction_queued=context.extraction_queued,
                memory_status=context.memory_status,
            )
        yield _sse("meta", service.serialize_stream_meta(context))

        completion: dict[str, Any] | None = None
        async for update in service.generate_reply_stream(context):
            if update["type"] == "delta":
                yield _sse("delta", {"text": update["text"]})
            elif update["type"] == "complete":
                completion = update

        if completion is None:
            raise RuntimeError("模型流在完成事件之前结束")

        result = await service.complete_stream_async(
            context,
            reply=completion["reply"],
            token_usage=completion["token_usage"],
            llm_ms=completion["llm_ms"],
        )
        # A client must never observe done until the complete assistant L0 write
        # is durable. If this commit fails, only an error event is emitted.
        await db.commit()
        yield _sse("done", result)
    except asyncio.CancelledError:
        await db.rollback()
        logger.info(
            "Chat stream disconnected before completion: event_id=%s",
            context.write_event_id if context is not None else None,
        )
        raise
    except ModelNotConfiguredError as exc:
        await db.rollback()
        yield _sse(
            "error",
            {
                "error": "ModelNotConfigured",
                "message": str(exc),
                "recoverable": False,
            },
        )
    except Exception:
        await db.rollback()
        logger.exception(
            "Chat stream failed: event_id=%s",
            context.write_event_id if context is not None else None,
        )
        yield _sse(
            "error",
            {
                "error": "ChatStreamError",
                "message": "回答生成中断，请重试",
                "recoverable": True,
            },
        )


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    status_code=status.HTTP_200_OK,
    summary="流式记忆增强对话",
    tags=["Chat"],
)
async def chat_stream(
    request: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    tenant: Annotated[Tenant | None, Depends(get_authenticated_tenant)],
) -> StreamingResponse:
    """Stream meta/delta/done/error events while memory status stays separate."""
    assert_tenant_access(request.tenant_id, tenant)
    service = ChatService(db)
    if not service.has_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "ModelNotConfigured",
                "message": "回答模型尚未配置，请完成 CHAT_API_KEY 或 OPENAI_API_KEY 及模型地址配置后再开始对话",
            },
        )

    return StreamingResponse(
        _chat_event_stream(request=request, db=db, service=service),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/chat/memory-status/{event_id}",
    response_model=MemoryStatusResponse,
    summary="查询一轮对话的记忆处理状态",
    tags=["Chat"],
)
async def get_memory_status(
    event_id: UUID,
    tenant_id: Annotated[str, Query(min_length=1, max_length=128)],
    user_id: Annotated[str, Query(min_length=1, max_length=128)],
    agent_id: Annotated[str, Query(min_length=1, max_length=128)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    tenant: Annotated[Tenant | None, Depends(get_authenticated_tenant)],
) -> MemoryStatusResponse:
    """Return a tenant-scoped, frontend-safe view of extraction progress."""
    assert_tenant_access(tenant_id, tenant)
    try:
        agent_id = validate_agent_id(agent_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    event = await RawEventRepository(db).get_by_event_id_async(event_id)
    if (
        event is None
        or event.tenant_id != tenant_id
        or event.user_id != user_id
        or event.agent_id != agent_id
        or event.content.get("role") != "user"
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="对话事件不存在",
        )

    queue_task = await ExtractionQueueRepository(db).get_by_event_id_async(event_id)
    source_memories = []
    if queue_task is not None and queue_task.status == "completed":
        source_memories = await StructuredMemoryRepository(db).get_by_source_event_async(
            event_id,
            tenant_id,
            user_id,
        )
    memories = [
        memory for memory in source_memories if getattr(memory, "valid_to", None) is None
    ]
    retracted_memories = [
        memory for memory in source_memories if getattr(memory, "valid_to", None) is not None
    ]

    if queue_task is None or (
        queue_task.status == "completed" and not source_memories
    ):
        processing_status: MemoryProcessingStatus = "skipped"
        message = "本轮消息未提取出新记忆"
    elif queue_task.status == "completed":
        if memories:
            processing_status = "completed"
            message = f"本轮新增 {len(memories)} 条记忆"
            if retracted_memories:
                message += f"，撤回 {len(retracted_memories)} 条记忆"
        else:
            processing_status = "retracted"
            message = f"本轮撤回 {len(retracted_memories)} 条记忆"
    elif queue_task.status == "processing":
        processing_status = "processing"
        message = "正在整理记忆"
    elif queue_task.status == "failed":
        processing_status = "failed"
        message = "记忆整理失败，可稍后重试"
    else:
        processing_status = "pending"
        message = "等待整理记忆"

    return MemoryStatusResponse(
        event_id=event_id,
        agent_id=event.agent_id,
        status=processing_status,
        memory_count=len(memories),
        retracted_count=len(retracted_memories),
        memories=[
            ExtractedMemory(
                id=memory.id,
                memory_id=str(memory.memory_id),
                content=memory.content,
                memory_type=memory.memory_type,
                confidence=memory.confidence,
                agent_id=memory.agent_id,
                fact_time_scope=memory.fact_time_scope,
                fact_valid_from=memory.fact_valid_from,
                fact_valid_to=memory.fact_valid_to,
                assertion_status=getattr(memory, "assertion_status", None),
                event_time_from=getattr(memory, "event_time_from", None),
                event_time_to=getattr(memory, "event_time_to", None),
            )
            for memory in memories
        ],
        message=message,
    )
