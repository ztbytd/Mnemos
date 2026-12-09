"""写入接口 - POST /api/v1/write

功能:
- 接收原始事件写入请求
- 验证输入参数
- 返回写入结果
"""

import logging
from time import perf_counter
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import (
    assert_tenant_access,
    get_async_session,
    get_authenticated_tenant,
    get_ingestion_service,
)
from mnemos.api.models import WriteRequest, WriteResponse, ErrorResponse
from mnemos.core.ingestion.service import IngestionService
from mnemos.core.retrieval.cache import invalidate_recall_cache
from mnemos.config.settings import settings
from mnemos.tasks.extraction import enqueue_extraction_task
from mnemos.storage.models import Tenant
from mnemos.utils.performance_metrics import record_request_metrics

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/write",
    response_model=WriteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="写入原始事件",
    description="写入新的原始事件到 L0 层,触发记忆抽取流程",
    responses={
        201: {
            "description": "事件已成功写入",
            "model": WriteResponse,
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
async def write_event(
    request: WriteRequest,
    session: Annotated[AsyncSession, Depends(get_async_session)],
    tenant: Annotated[Optional[Tenant], Depends(get_authenticated_tenant)],
) -> WriteResponse:
    """写入原始事件

    写入流程:
    1. 验证请求参数 (通过 Pydantic 自动完成)
    2. 写入 L0 原样层 (幂等性保证)
    3. 判断是否需要抽取
    4. 如需抽取,加入异步队列
    5. 返回写入结果

    Args:
        request: 写入请求
        session: 数据库会话

    Returns:
        WriteResponse: 写入响应

    Raises:
        HTTPException: 写入失败
    """
    assert_tenant_access(request.tenant_id, tenant)
    l0_started_at = perf_counter()
    try:
        # 创建写入服务实例
        ingestion_service = IngestionService(session)

        # 写入原始事件
        event, extraction_queued = await ingestion_service.write_raw_event_async(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            agent_id=request.agent_id,
            event_type=request.event_type,
            content=request.content,
            event_id=request.event_id,
            session_id=request.session_id,
            metadata=request.metadata,
        )

        # 先提交 L0 与队列表记录，再投递 Celery，避免 Worker 读取到未提交事务。
        await session.commit()
        record_request_metrics(
            l0_write_ms=(perf_counter() - l0_started_at) * 1000,
        )
        await invalidate_recall_cache(request.tenant_id, request.user_id)
        if extraction_queued and not settings.testing:
            try:
                enqueue_extraction_task(
                    str(event.event_id), request.tenant_id, request.user_id
                )
            except Exception:
                # 数据库中的 pending 记录保留，便于后续重投；写入本身仍然成功。
                logger.exception(
                    'Extraction dispatch failed; pending queue record retained: event_id=%s',
                    event.event_id,
                )

        logger.info(
            f"Event written successfully: event_id={event.event_id}, "
            f"tenant={request.tenant_id}, user={request.user_id}, "
            f"extraction_queued={extraction_queued}"
        )

        # 构造响应
        return WriteResponse(
            event_id=event.event_id,
            agent_id=event.agent_id,
            status="accepted",
            extraction_queued=extraction_queued,
            created_at=event.created_at,
        )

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
        logger.error(f"Failed to write event: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "InternalServerError",
                "message": "写入事件失败,请稍后重试",
            },
        )
