"""Operations dashboard API."""

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import get_db_session, require_admin
from mnemos.config.settings import settings
from mnemos.storage.models import ExtractionQueue, OperationAlert, RequestMetric, Tenant
from mnemos.tasks.extraction import enqueue_extraction_task

router = APIRouter(dependencies=[Depends(require_admin)])
logger = logging.getLogger(__name__)


class OperationAlertResponse(BaseModel):
    id: int
    severity: str
    alert_type: str
    message: str
    tenant_id: Optional[str]
    tenant_name: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class LatencyStageSummary(BaseModel):
    key: str
    label: str
    average_ms: Optional[float]
    p95_ms: Optional[float]
    sample_count: int


class OperationsOverviewResponse(BaseModel):
    online_tenants: int
    today_request_count: int
    average_latency_ms: Optional[float]
    queue_pending: int
    queue_processing: int
    queue_failed: int
    oldest_pending_seconds: Optional[int]
    oldest_processing_seconds: Optional[int]
    queue_status: str
    queue_message: str
    latency_stages: List[LatencyStageSummary]
    embedding_request_count: int
    embedding_text_count: int
    alerts: List[OperationAlertResponse]


class FailedExtractionTaskResponse(BaseModel):
    id: int
    event_id: str
    tenant_id: str
    user_id: str
    retry_count: int
    max_retries: int
    error_message: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]


class RetryExtractionTaskResponse(BaseModel):
    id: int
    status: str
    dispatched: bool
    message: str


def _age_seconds(now: datetime, value: Optional[datetime]) -> Optional[int]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return max(0, int((now - value).total_seconds()))


def queue_health(
    *,
    failed: int,
    pending: int,
    processing: int,
    oldest_pending_seconds: Optional[int],
    oldest_processing_seconds: Optional[int],
) -> tuple[str, str]:
    """Convert queue metrics into an actionable operator-facing state."""
    if failed:
        return "error", f"有 {failed} 个抽取任务最终失败，需要人工检查或重投"
    if (
        oldest_processing_seconds is not None
        and oldest_processing_seconds >= settings.ops_queue_processing_warning_seconds
    ):
        return "warning", "存在长时间未完成的抽取任务，恢复调度器将自动处理"
    if (
        oldest_pending_seconds is not None
        and oldest_pending_seconds >= settings.ops_queue_pending_warning_seconds
    ):
        return "warning", "抽取任务等待时间超过阈值，请检查 Worker 与 Redis"
    if pending or processing:
        return "busy", f"队列正在处理：等待 {pending}，处理中 {processing}"
    return "healthy", "抽取队列运行正常，当前无积压"


async def _latency_stage(
    db: AsyncSession,
    *,
    key: str,
    label: str,
    column,
    since_column,
    since: datetime,
) -> LatencyStageSummary:
    """Aggregate one nullable latency column without loading raw samples."""
    count, average, p95 = (
        await db.execute(
            select(
                func.count(column),
                func.avg(column),
                func.percentile_cont(0.95).within_group(column),
            ).where(
                since_column >= since,
                column.isnot(None),
            )
        )
    ).one()
    return LatencyStageSummary(
        key=key,
        label=label,
        average_ms=round(float(average), 1) if average is not None else None,
        p95_ms=round(float(p95), 1) if p95 is not None else None,
        sample_count=int(count),
    )


@router.get("/ops/overview", response_model=OperationsOverviewResponse, tags=["Operations"])
async def get_operations_overview(
    alert_limit: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_db_session),
) -> OperationsOverviewResponse:
    """Return the dashboard's current business metrics and recent alert history."""
    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    online_since = now - timedelta(seconds=settings.ops_online_window_seconds)

    online_tenants = (
        await db.execute(
            select(func.count(func.distinct(RequestMetric.tenant_id))).where(
                RequestMetric.tenant_id.isnot(None),
                RequestMetric.created_at >= online_since,
                RequestMetric.status_code >= 200,
                RequestMetric.status_code < 400,
            )
        )
    ).scalar_one()
    request_stats = (
        await db.execute(
            select(
                func.count(RequestMetric.id),
                func.avg(RequestMetric.latency_ms),
            ).where(RequestMetric.created_at >= today_start)
        )
    ).one()
    alerts = (
        await db.execute(
            select(OperationAlert, Tenant.name)
            .outerjoin(Tenant, OperationAlert.tenant_id == Tenant.tenant_id)
            .order_by(OperationAlert.created_at.desc())
            .limit(alert_limit)
        )
    ).all()
    queue_rows = (
        await db.execute(
            select(ExtractionQueue.status, func.count(ExtractionQueue.id))
            .group_by(ExtractionQueue.status)
        )
    ).all()
    queue_counts = {str(status): int(count) for status, count in queue_rows}
    oldest_pending_at = (
        await db.execute(
            select(func.min(ExtractionQueue.created_at)).where(
                ExtractionQueue.status == "pending"
            )
        )
    ).scalar_one()
    oldest_processing_at = (
        await db.execute(
            select(func.min(ExtractionQueue.started_at)).where(
                ExtractionQueue.status == "processing"
            )
        )
    ).scalar_one()
    oldest_pending_seconds = _age_seconds(now, oldest_pending_at)
    oldest_processing_seconds = _age_seconds(now, oldest_processing_at)
    queue_status, queue_message = queue_health(
        failed=queue_counts.get("failed", 0),
        pending=queue_counts.get("pending", 0),
        processing=queue_counts.get("processing", 0),
        oldest_pending_seconds=oldest_pending_seconds,
        oldest_processing_seconds=oldest_processing_seconds,
    )
    request_stage_specs = [
        ("request_total", "请求总耗时", RequestMetric.latency_ms),
        ("recall", "记忆召回", RequestMetric.recall_ms),
        ("chat_llm", "对话 LLM", RequestMetric.chat_llm_ms),
        ("chat_ttft", "流式首 Token", RequestMetric.ttft_ms),
        ("l0_write", "L0 写入", RequestMetric.l0_write_ms),
        ("request_embedding", "请求内 Embedding", RequestMetric.embedding_ms),
    ]
    extraction_stage_specs = [
        ("queue_wait", "队列等待", ExtractionQueue.queue_wait_ms),
        ("extraction_total", "抽取总耗时", ExtractionQueue.processing_ms),
        ("extraction_llm", "抽取 LLM", ExtractionQueue.extraction_llm_ms),
        (
            "conflict_detection",
            "冲突检测",
            ExtractionQueue.conflict_detection_ms,
        ),
        ("embedding", "Embedding", ExtractionQueue.embedding_ms),
    ]
    latency_stages = [
        await _latency_stage(
            db,
            key=key,
            label=label,
            column=column,
            since_column=RequestMetric.created_at,
            since=today_start,
        )
        for key, label, column in request_stage_specs
    ]
    latency_stages.extend(
        [
            await _latency_stage(
                db,
                key=key,
                label=label,
                column=column,
                since_column=ExtractionQueue.completed_at,
                since=today_start,
            )
            for key, label, column in extraction_stage_specs
        ]
    )
    embedding_counts = (
        await db.execute(
            select(
                func.coalesce(func.sum(ExtractionQueue.embedding_request_count), 0),
                func.coalesce(func.sum(ExtractionQueue.embedding_text_count), 0),
            ).where(ExtractionQueue.completed_at >= today_start)
        )
    ).one()
    request_embedding_counts = (
        await db.execute(
            select(
                func.coalesce(func.sum(RequestMetric.embedding_request_count), 0),
                func.coalesce(func.sum(RequestMetric.embedding_text_count), 0),
            ).where(RequestMetric.created_at >= today_start)
        )
    ).one()

    return OperationsOverviewResponse(
        online_tenants=online_tenants,
        today_request_count=request_stats[0],
        average_latency_ms=round(float(request_stats[1]), 1)
        if request_stats[1] is not None
        else None,
        queue_pending=queue_counts.get("pending", 0),
        queue_processing=queue_counts.get("processing", 0),
        queue_failed=queue_counts.get("failed", 0),
        oldest_pending_seconds=oldest_pending_seconds,
        oldest_processing_seconds=oldest_processing_seconds,
        queue_status=queue_status,
        queue_message=queue_message,
        latency_stages=latency_stages,
        embedding_request_count=int(embedding_counts[0])
        + int(request_embedding_counts[0]),
        embedding_text_count=int(embedding_counts[1])
        + int(request_embedding_counts[1]),
        alerts=[
            OperationAlertResponse.model_validate(alert).model_copy(
                update={"tenant_name": tenant_name}
            )
            for alert, tenant_name in alerts
        ],
    )


@router.get(
    "/ops/queue/failed",
    response_model=List[FailedExtractionTaskResponse],
    tags=["Operations"],
)
async def list_failed_extraction_tasks(
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db_session),
) -> List[FailedExtractionTaskResponse]:
    """Return failed jobs with enough context for diagnosis."""
    tasks = (
        await db.execute(
            select(ExtractionQueue)
            .where(ExtractionQueue.status == "failed")
            .order_by(
                ExtractionQueue.completed_at.desc().nullslast(),
                ExtractionQueue.id.desc(),
            )
            .limit(limit)
        )
    ).scalars().all()
    return [
        FailedExtractionTaskResponse(
            id=task.id,
            event_id=str(task.event_id),
            tenant_id=task.tenant_id,
            user_id=task.user_id,
            retry_count=task.retry_count,
            max_retries=task.max_retries,
            error_message=task.error_message,
            created_at=task.created_at,
            completed_at=task.completed_at,
        )
        for task in tasks
    ]


@router.post(
    "/ops/queue/{task_id}/retry",
    response_model=RetryExtractionTaskResponse,
    tags=["Operations"],
)
async def retry_failed_extraction_task(
    task_id: int,
    db: AsyncSession = Depends(get_db_session),
) -> RetryExtractionTaskResponse:
    """Reset a terminally failed job and publish it through the normal queue path."""
    task = await db.get(ExtractionQueue, task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="抽取任务不存在")
    if task.status != "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="只有 failed 状态的抽取任务可以人工重投",
        )

    newer_completed_task = await db.scalar(
        select(ExtractionQueue.id)
        .where(
            ExtractionQueue.tenant_id == task.tenant_id,
            ExtractionQueue.user_id == task.user_id,
            ExtractionQueue.id > task.id,
            ExtractionQueue.status == "completed",
        )
        .order_by(ExtractionQueue.id.asc())
        .limit(1)
    )
    if newer_completed_task is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "该用户已有更新事件完成抽取，直接重投会破坏时间顺序；"
                "请在人工复核中依据原始事件修正记忆"
            ),
        )

    task.status = "pending"
    task.retry_count = 0
    task.started_at = None
    task.completed_at = None
    task.last_dispatched_at = None
    await db.commit()

    try:
        await run_in_threadpool(
            enqueue_extraction_task,
            str(task.event_id),
            task.tenant_id,
            task.user_id,
        )
    except Exception:
        # pending 状态会被补偿调度器再次发现，接口必须如实说明本次没有发布成功。
        logger.exception("Manual extraction retry dispatch failed: task_id=%s", task.id)
        return RetryExtractionTaskResponse(
            id=task.id,
            status="pending",
            dispatched=False,
            message="任务已恢复为待处理，本次发布失败，恢复调度器将自动重试",
        )

    return RetryExtractionTaskResponse(
        id=task.id,
        status="pending",
        dispatched=True,
        message="任务已重新投递",
    )
