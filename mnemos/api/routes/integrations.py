"""Tenant-scoped evidence and feedback APIs for SDK/MCP clients."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import (
    get_authenticated_tenant,
    get_db_session,
)
from mnemos.api.routes.admin import (
    CreateFeedbackRequest,
    FeedbackResponse,
    MemorySourcesResponse,
    SourceEventResponse,
    _to_feedback_response,
)
from mnemos.core.retrieval.evidence import EvidenceAssembler
from mnemos.storage.models import Tenant
from mnemos.storage.repositories import (
    MemoryFeedbackRepository,
    StructuredMemoryRepository,
)


router = APIRouter()


async def _tenant_memory(
    memory_id: int,
    tenant: Optional[Tenant],
    db: AsyncSession,
):
    memory = await StructuredMemoryRepository(db).get_by_id_async(memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    if tenant is not None and memory.tenant_id != tenant.tenant_id:
        # Do not reveal whether another tenant's memory exists.
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@router.get(
    "/evidence/{memory_id}",
    response_model=MemorySourcesResponse,
    tags=["Evidence"],
)
async def get_tenant_memory_sources(
    memory_id: int,
    context_window: int = Query(2, ge=0, le=10),
    db: AsyncSession = Depends(get_db_session),
    tenant: Optional[Tenant] = Depends(get_authenticated_tenant),
) -> MemorySourcesResponse:
    memory = await _tenant_memory(memory_id, tenant, db)
    source_events = await EvidenceAssembler(db).get_source_events_with_context_async(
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


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=201,
    tags=["Feedback"],
)
async def create_tenant_feedback(
    request: CreateFeedbackRequest,
    db: AsyncSession = Depends(get_db_session),
    tenant: Optional[Tenant] = Depends(get_authenticated_tenant),
) -> FeedbackResponse:
    memory = await _tenant_memory(request.memory_id, tenant, db)
    feedback = await MemoryFeedbackRepository(db).create_async(
        memory_id=memory.id,
        feedback_type=request.feedback_type,
        comment=request.comment,
        reporter=request.reporter,
    )
    await db.commit()
    return _to_feedback_response(feedback, memory)
