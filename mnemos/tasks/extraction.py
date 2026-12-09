"""抽取任务 - Celery 异步任务

本模块实现:
- 异步抽取任务
- 按 user_id 路由保证顺序执行
- 错误处理和重试
"""

import hashlib
from datetime import datetime, timedelta
from time import perf_counter
from typing import Any, Dict
from uuid import UUID

from celery import Task
from celery.exceptions import Retry
from sqlalchemy import create_engine, or_, select, text
from sqlalchemy.orm import sessionmaker

from mnemos.config.settings import settings
from mnemos.core.ingestion.classifier import ExtractionClassifier
from mnemos.core.ingestion.extractor import MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.ingestion.source_context import load_source_context
from mnemos.core.retrieval.cache import invalidate_recall_cache_sync
from mnemos.storage.models import ExtractionQueue
from mnemos.storage.repositories.extraction_queue import ExtractionQueueRepository
from mnemos.storage.repositories.raw_events import RawEventRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.tasks.worker import celery_app

# 创建数据库引擎和会话工厂
engine = create_engine(
    settings.database_url_str,
    pool_size=settings.database_pool_size,
    pool_timeout=settings.database_pool_timeout,
    pool_recycle=settings.database_pool_recycle,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _user_lock_key(tenant_id: str, user_id: str) -> int:
    """Build a stable signed 64-bit PostgreSQL advisory-lock key."""
    digest = hashlib.sha256(f"{tenant_id}\0{user_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return value if value < 2**63 else value - 2**64


def _publish_extraction(event_id: UUID, tenant_id: str, user_id: str) -> None:
    extract_memory_task.apply_async(
        args=[str(event_id), tenant_id, user_id],
        queue="extraction",
    )


def _publish_and_record(db: Any, task: ExtractionQueue) -> None:
    """Publish one task and record metadata only after broker acceptance."""
    _publish_extraction(task.event_id, task.tenant_id, task.user_id)
    task.last_dispatched_at = datetime.utcnow()
    task.dispatch_count += 1
    db.commit()


def _republish_previous_task(db: Any, task: ExtractionQueue) -> None:
    """Reset blocked earlier work before safely republishing it."""
    task.status = "pending"
    task.started_at = None
    task.last_dispatched_at = None
    db.commit()
    _publish_and_record(db, task)


def _failure_state(retry_count: int, max_retries: int) -> str:
    """Keep retryable work active so later events cannot overtake it."""
    return "pending" if retry_count < max_retries else "failed"


def _queue_wait_ms(created_at: datetime, started_at: datetime) -> float:
    """Calculate queue wait for timestamps returned as naive or UTC-aware."""
    if created_at.tzinfo is not None:
        created_at = created_at.replace(tzinfo=None)
    if started_at.tzinfo is not None:
        started_at = started_at.replace(tzinfo=None)
    return round(max(0.0, (started_at - created_at).total_seconds() * 1000), 2)


def _set_processing_ms(task: ExtractionQueue, started_at: float | None) -> None:
    if started_at is not None:
        task.processing_ms = round((perf_counter() - started_at) * 1000, 2)


class ExtractionTask(Task):
    """抽取任务基类

    实现任务的错误处理和重试逻辑。
    """

    autoretry_for = (Exception,)
    retry_kwargs = {"max_retries": 3}
    retry_backoff = True
    retry_backoff_max = 600
    retry_jitter = True


@celery_app.task(
    base=ExtractionTask,
    bind=True,
    name="mnemos.tasks.extraction.extract_memory_task",
    queue="extraction",
)
def extract_memory_task(self: Task, event_id: str, tenant_id: str, user_id: str) -> Dict[str, Any]:
    """抽取记忆任务

    Args:
        self: Celery Task 实例
        event_id: 事件 ID (UUID 字符串)
        tenant_id: 租户 ID
        user_id: 用户 ID

    Returns:
        Dict[str, Any]: 任务执行结果
    """
    event_uuid = UUID(event_id)
    db = SessionLocal()
    queue_repo = ExtractionQueueRepository(db)
    task = None
    lock_key = _user_lock_key(tenant_id, user_id)
    lock_acquired = False
    lock_connection = None
    processing_started_at: float | None = None
    extraction_llm_ms: float | None = None
    conflict_detection_ms: float | None = None
    embedding_ms: float | None = None
    embedding_request_count = 0
    embedding_text_count = 0

    try:
        # Session-level advisory lock serializes the complete extraction flow for
        # one tenant/user even when the worker pool has multiple processes. It
        # must use a dedicated connection: the business Session commits several
        # times and may return its connection to the pool between commits.
        lock_connection = engine.connect()
        lock_acquired = bool(
            lock_connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": lock_key},
            ).scalar()
        )
        if not lock_acquired:
            # 这是资源竞争而非业务失败，给足重试次数且不增加数据库 retry_count。
            raise self.retry(countdown=2, max_retries=100)

        # 1. 更新任务状态为 processing
        task = queue_repo.get_by_event_id(event_uuid)
        if not task:
            return {
                "status": "error",
                "message": f"任务不存在: {event_id}",
            }

        # At-least-once delivery is expected. Completed work must be a no-op.
        if task.status == "completed":
            return {
                "status": "success",
                "message": "任务已完成，本次重复投递已忽略",
                "duplicate_delivery": True,
            }

        # Celery FIFO is not sufficient with multiple worker processes. If an
        # older task for the same user is unfinished, republish that task first
        # and defer the current one without consuming its business retry count.
        previous = db.execute(
            select(ExtractionQueue)
            .where(
                ExtractionQueue.tenant_id == tenant_id,
                ExtractionQueue.user_id == user_id,
                ExtractionQueue.id < task.id,
                ExtractionQueue.status.in_(("pending", "processing")),
            )
            .order_by(ExtractionQueue.id.asc())
            .limit(1)
        ).scalar_one_or_none()
        if previous is not None:
            _republish_previous_task(db, previous)
            raise self.retry(countdown=3, max_retries=100)

        task.status = "processing"
        task.started_at = datetime.utcnow()
        processing_started_at = perf_counter()
        task.queue_wait_ms = _queue_wait_ms(task.created_at, task.started_at)
        task.processing_ms = None
        task.extraction_llm_ms = None
        task.conflict_detection_ms = None
        task.embedding_ms = None
        task.embedding_request_count = 0
        task.embedding_text_count = 0
        task.error_message = None
        queue_repo.update(task)
        db.commit()

        # 2. 获取原始事件
        raw_event_repo = RawEventRepository(db)
        event = raw_event_repo.get_by_event_id(event_uuid)
        if not event:
            task.status = "failed"
            task.error_message = f"原始事件不存在: {event_id}"
            task.completed_at = datetime.utcnow()
            _set_processing_ms(task, processing_started_at)
            queue_repo.update(task)
            db.commit()
            return {
                "status": "error",
                "message": task.error_message,
            }

        # A synchronous chat extraction may have committed the memories before
        # an old/retried Celery delivery arrives. Treat the source event as the
        # idempotency key so at-least-once delivery cannot create duplicates.
        memory_repo = StructuredMemoryRepository(db)
        if memory_repo.exists_for_source_event(event_uuid):
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            task.error_message = None
            _set_processing_ms(task, processing_started_at)
            queue_repo.update(task)
            db.commit()
            return {
                "status": "success",
                "message": "来源事件已完成抽取，本次重复投递已忽略",
                "duplicate_delivery": True,
            }

        # Re-check the current classifier so legacy assistant-message tasks are
        # completed without calling the model or polluting user memory.
        if not ExtractionClassifier().should_extract(event):
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            task.error_message = None
            _set_processing_ms(task, processing_started_at)
            queue_repo.update(task)
            db.commit()
            return {
                "status": "success",
                "memories_count": 0,
                "message": "事件不符合当前抽取规则，已安全跳过",
            }

        # 3. 抽取记忆
        extractor = MemoryExtractor()
        current_memories = memory_repo.get_valid_memories(
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=event.agent_id,
            limit=settings.extraction_context_limit + 1,
        )
        if len(current_memories) > settings.extraction_context_limit:
            raise ValueError(
                "当前有效记忆超过抽取上下文上限；已停止写入以避免错误覆盖"
            )
        extraction_started_at = perf_counter()
        try:
            extraction_result = extractor.extract(
                event, current_memories=current_memories,
                source_events=load_source_context(db, current_memories),
            )
        finally:
            extraction_llm_ms = round(
                (perf_counter() - extraction_started_at) * 1000,
                2,
            )
        task.extraction_llm_ms = extraction_llm_ms

        if not extraction_result.memories:
            # 没有抽取到记忆,标记任务完成
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            _set_processing_ms(task, processing_started_at)
            queue_repo.update(task)
            db.commit()
            return {
                "status": "success",
                "memories_count": 0,
                "message": "没有抽取到记忆",
                "semantic_review_notes": extraction_result.semantic_review_notes,
                "temporal_normalizations": [
                    item.model_dump() for item in extraction_result.temporal_normalizations
                ],
            }

        # 4. 保存记忆、检测冲突并批量建立 L2。同步与异步 Chat
        # 共用同一服务，确保每段文本在本事件内最多向量化一次。
        persistence_service = MemoryPersistenceService(db)
        try:
            saved_memories = persistence_service.store(
                extraction_result.memories,
                source_event_id=event_uuid,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=event.agent_id,
                current_memories=current_memories,
            )
        finally:
            persistence_metrics = persistence_service.last_metrics
            conflict_detection_ms = persistence_metrics.conflict_detection_ms
            embedding_ms = persistence_metrics.embedding_ms
            embedding_request_count = persistence_metrics.embedding_request_count
            embedding_text_count = persistence_metrics.embedding_text_count
        task.conflict_detection_ms = conflict_detection_ms
        task.embedding_ms = embedding_ms
        task.embedding_request_count = embedding_request_count
        task.embedding_text_count = embedding_text_count

        # 提交所有更改
        db.commit()
        invalidate_recall_cache_sync(tenant_id, user_id)

        # 5. 更新任务状态为 completed
        task.status = "completed"
        task.completed_at = datetime.utcnow()
        _set_processing_ms(task, processing_started_at)
        queue_repo.update(task)
        db.commit()

        return {
            "status": "success",
            "memories_count": len(saved_memories),
            "memories": [
                {
                    "memory_id": str(mem.memory_id),
                    "memory_type": mem.memory_type,
                    "content": mem.content,
                }
                for mem in saved_memories
            ],
            "tokens_used": extraction_result.tokens_used,
            "semantic_review_notes": extraction_result.semantic_review_notes,
            "temporal_normalizations": [
                item.model_dump() for item in extraction_result.temporal_normalizations
            ],
        }

    except Retry:
        db.rollback()
        raise
    except Exception as e:
        # 记录错误
        db.rollback()

        # 更新任务状态
        task = queue_repo.get_by_event_id(event_uuid)
        if task:
            task.error_message = str(e)
            task.retry_count += 1
            task.status = _failure_state(task.retry_count, task.max_retries)
            task.extraction_llm_ms = extraction_llm_ms
            task.conflict_detection_ms = conflict_detection_ms
            task.embedding_ms = embedding_ms
            task.embedding_request_count = embedding_request_count
            task.embedding_text_count = embedding_text_count
            _set_processing_ms(task, processing_started_at)
            task.started_at = None
            task.completed_at = datetime.utcnow() if task.status == "failed" else None
            queue_repo.update(task)
            db.commit()

        # 如果还可以重试,则抛出异常触发重试
        if task and task.can_retry():
            raise

        return {
            "status": "error",
            "message": str(e),
            "retry_count": task.retry_count if task else 0,
        }

    finally:
        if lock_acquired:
            try:
                assert lock_connection is not None
                lock_connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key},
                )
                lock_connection.commit()
            except Exception:
                if lock_connection is not None:
                    lock_connection.rollback()
        if lock_connection is not None:
            lock_connection.close()
        db.close()


def enqueue_extraction_task(event_id: str, tenant_id: str, user_id: str) -> None:
    """Publish committed work, then record successful dispatch metadata.

    Publishing first deliberately prefers a harmless duplicate over a stranded
    task: if broker publication fails, last_dispatched_at remains unchanged and
    the next recovery scan can retry immediately.
    """
    event_uuid = UUID(event_id)
    db = SessionLocal()
    try:
        task = ExtractionQueueRepository(db).get_by_event_id(event_uuid)
        if task is None or task.status == "completed":
            return
        _publish_and_record(db, task)
    finally:
        db.close()


@celery_app.task(
    name="mnemos.tasks.extraction.recover_extraction_tasks",
    queue="extraction-recovery",
)
def recover_extraction_tasks(limit: int = 100) -> Dict[str, Any]:
    """Republish stranded pending tasks and reset orphaned processing tasks."""
    db = SessionLocal()
    now = datetime.utcnow()
    dispatch_cutoff = now - timedelta(seconds=settings.extraction_dispatch_timeout_seconds)
    processing_cutoff = now - timedelta(seconds=settings.extraction_processing_timeout_seconds)
    try:
        tasks = list(
            db.execute(
                select(ExtractionQueue)
                .where(
                    or_(
                        (
                            (ExtractionQueue.status == "pending")
                            & or_(
                                ExtractionQueue.last_dispatched_at.is_(None),
                                ExtractionQueue.last_dispatched_at < dispatch_cutoff,
                            )
                        ),
                        (
                            (ExtractionQueue.status == "processing")
                            & (ExtractionQueue.started_at < processing_cutoff)
                        ),
                    )
                )
                .order_by(
                    ExtractionQueue.priority.desc(),
                    ExtractionQueue.created_at.asc(),
                )
                .limit(limit)
            ).scalars()
        )

        payloads: list[ExtractionQueue] = []
        for task in tasks:
            if task.status == "processing":
                task.status = "pending"
                task.started_at = None
                task.error_message = "检测到失联的 processing 任务，已自动重新投递"
            payloads.append(task)
        db.commit()

        published = 0
        for task in payloads:
            try:
                _publish_extraction(
                    task.event_id,
                    task.tenant_id,
                    task.user_id,
                )
                task.last_dispatched_at = now
                task.dispatch_count += 1
                published += 1
            except Exception:
                # 保留旧的/空投递时间，下一轮补偿扫描可立即再次发现。
                continue
        db.commit()
        return {"status": "success", "scanned": len(tasks), "published": published}
    finally:
        db.close()
