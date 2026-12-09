"""召回接口 - POST /api/v1/recall

功能:
- 接收召回请求
- 多路召回 + 重排序
- 返回带证据链的记忆列表
"""

import logging
from time import perf_counter
from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import (
    assert_tenant_access,
    get_async_session,
    get_authenticated_tenant,
)
from mnemos.api.models import (
    RecallRequest,
    RecallResponse,
    MemoryItem,
    SourceReference,
    OriginalSourceEvent,
    ValidPeriod,
    ErrorResponse,
)
from mnemos.core.retrieval.service import RecallService
from mnemos.core.retrieval.cache import get_cached_recall, set_cached_recall
from mnemos.core.retrieval.retrievers.temporal import TimeRange
from mnemos.storage.models import Tenant
from mnemos.utils.performance_metrics import record_request_metrics

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/recall",
    response_model=RecallResponse,
    status_code=status.HTTP_200_OK,
    summary="召回相关记忆",
    description="根据查询召回相关记忆,返回带证据链的结果列表",
    responses={
        200: {
            "description": "召回成功",
            "model": RecallResponse,
        },
        400: {
            "description": "请求参数验证失败",
            "model": ErrorResponse,
        },
        500: {
            "description": "服务器内部错误",
            "model": ErrorResponse,
        },
    },
)
async def recall_memories(
    request: RecallRequest,
    session: Annotated[AsyncSession, Depends(get_async_session)],
    tenant: Annotated[Optional[Tenant], Depends(get_authenticated_tenant)],
) -> RecallResponse:
    """召回相关记忆

    召回流程:
    1. 验证请求参数 (通过 Pydantic 自动完成)
    2. 多路召回依次执行 (语义 + 关键词 + 时序)
    3. 结果融合与重排序
    4. 置信度过滤
    5. 证据链组装
    6. Token budget 控制
    7. 返回结果

    Args:
        request: 召回请求
        session: 数据库会话

    Returns:
        RecallResponse: 召回响应

    Raises:
        HTTPException: 召回失败
    """
    assert_tenant_access(request.tenant_id, tenant)
    recall_started_at = perf_counter()
    try:
        request_payload = request.model_dump(mode="json")
        cached_payload = await get_cached_recall(
            request.tenant_id,
            request.user_id,
            request_payload,
        )
        if cached_payload is not None:
            try:
                record_request_metrics(
                    recall_ms=(perf_counter() - recall_started_at) * 1000,
                )
                return RecallResponse.model_validate(cached_payload)
            except ValueError:
                logger.warning("Discarding invalid recall cache entry", exc_info=True)

        # 创建召回服务实例
        recall_service = RecallService(session)

        # 准备时间范围参数
        time_range = None
        if request.time_range is not None:
            time_range = TimeRange(
                start=request.time_range.start,
                end=request.time_range.end,
            )

        # 执行召回
        memories_with_evidence, detected_intent, intent_confidence = (
            await recall_service.recall_async(
                query=request.query,
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                agent_id=request.agent_id,
                limit=request.limit,
                min_confidence=request.min_confidence,
                time_range=time_range,
                token_budget=request.token_budget,
            )
        )

        logger.info(
            f"Recall completed: query='{request.query[:50]}...', "
            f"tenant={request.tenant_id}, user={request.user_id}, "
            f"results={len(memories_with_evidence)}"
        )

        # 转换为 API 响应格式
        memory_items: List[MemoryItem] = []
        for mem_with_evidence in memories_with_evidence:
            memory = mem_with_evidence.memory

            # 构造 SourceReference
            source_ref = SourceReference(
                event_ids=memory.source_event_ids,
                created_at=memory.created_at,
            )

            # 构造 ValidPeriod
            valid_period = ValidPeriod(
                from_time=memory.valid_from,
                to_time=memory.valid_to,
            )

            # 构造 MemoryItem
            memory_item = MemoryItem(
                memory_id=memory.memory_id,
                agent_id=memory.agent_id,
                content=memory.content,
                memory_type=memory.memory_type,
                confidence=memory.confidence,
                source_ref=source_ref,
                source_events=[
                    OriginalSourceEvent(
                        event_id=event.event_id,
                        event_type=event.event_type,
                        content=event.content,
                        created_at=event.created_at,
                    )
                    for event in mem_with_evidence.source_events
                ],
                source_spans=[
                    {
                        "event_id": span.event_id,
                        "field": span.field,
                        "start": span.start,
                        "end": span.end,
                        "quote": span.quote,
                        "match": span.match,
                    }
                    for span in getattr(mem_with_evidence, "source_spans", [])
                ],
                evidence_role=getattr(mem_with_evidence, "evidence_role", "unknown"),
                support_status=getattr(mem_with_evidence, "support_status", "selected"),
                valid_period=valid_period,
                fact_time_scope=memory.fact_time_scope,
                fact_valid_from=memory.fact_valid_from,
                fact_valid_to=memory.fact_valid_to,
                assertion_status=getattr(memory, "assertion_status", None),
                event_time_from=getattr(memory, "event_time_from", None),
                event_time_to=getattr(memory, "event_time_to", None),
                recall_score=mem_with_evidence.score,
            )
            memory_items.append(memory_item)

        # 估算 token 数量
        estimated_tokens = recall_service._estimate_token_count(memories_with_evidence)

        # 获取召回策略描述
        if recall_service.enable_intent_routing:
            strategy = recall_service.intent_router.route(detected_intent)
            retrieval_strategy = strategy.get_description()
        else:
            retrieval_strategy = "semantic+keyword+temporal"

        # 构造响应
        response = RecallResponse(
            memories=memory_items,
            total=len(memory_items),
            retrieval_strategy=retrieval_strategy,
            detected_intent=detected_intent.value,
            intent_confidence=intent_confidence,
            estimated_tokens=estimated_tokens,
        )
        await set_cached_recall(
            request.tenant_id,
            request.user_id,
            request_payload,
            response.model_dump(mode="json"),
        )
        record_request_metrics(
            recall_ms=(perf_counter() - recall_started_at) * 1000,
        )
        return response

    except ValueError as e:
        # 参数验证错误
        logger.warning(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "ValidationError",
                "message": str(e),
            },
        )

    except Exception as e:
        # 其他错误
        logger.error(f"Failed to recall memories: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "InternalServerError",
                "message": "召回记忆失败,请稍后重试",
            },
        )
