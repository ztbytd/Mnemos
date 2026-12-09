"""FastAPI 应用主入口"""

import json
import logging
import time
from time import perf_counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select, text

from mnemos.config.settings import settings
from mnemos.api.rate_limit import check_rate_limit, rate_limit_identity
from mnemos.storage.database import AsyncSessionLocal, async_engine
from mnemos.storage.models import OperationAlert, RequestMetric
from mnemos.api.models import HealthCheckResponse, ServiceStatus
from mnemos.utils.redis_runtime import close_async_redis
from mnemos.utils.performance_metrics import (
    begin_request_metrics,
    reset_request_metrics,
)

# 配置日志
logging.basicConfig(
    level=logging.DEBUG if settings.debug else getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

API_PREFIX = settings.api_prefix.rstrip("/")
TRACKED_BUSINESS_PATHS = {
    f"{API_PREFIX}/write",
    f"{API_PREFIX}/recall",
    f"{API_PREFIX}/chat",
    f"{API_PREFIX}/chat/stream",
}


async def _tenant_id_from_request(request: Request) -> str | None:
    """Read the tenant ID from a tracked JSON request without logging its body."""
    try:
        payload = json.loads((await request.body()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    tenant_id = payload.get("tenant_id") if isinstance(payload, dict) else None
    return tenant_id if isinstance(tenant_id, str) and tenant_id else None


async def _persist_request_metric(
    *,
    tenant_id: str | None,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
    stage_metrics: dict[str, float] | None = None,
) -> None:
    """Persist metrics without allowing observability failures to fail requests."""
    try:
        async with AsyncSessionLocal() as session:
            stage_metrics = stage_metrics or {}
            route_class, warning_threshold, critical_threshold = (
                _request_thresholds(path)
            )
            metric = RequestMetric(
                tenant_id=tenant_id,
                method=method,
                path=path,
                status_code=status_code,
                latency_ms=round(latency_ms, 2),
                route_class=route_class,
                warning_threshold_ms=warning_threshold,
                critical_threshold_ms=critical_threshold,
                recall_ms=stage_metrics.get("recall_ms"),
                chat_llm_ms=stage_metrics.get("chat_llm_ms"),
                ttft_ms=stage_metrics.get("ttft_ms"),
                l0_write_ms=stage_metrics.get("l0_write_ms"),
                embedding_ms=stage_metrics.get("embedding_ms"),
                embedding_request_count=int(
                    stage_metrics.get("embedding_request_count", 0)
                ),
                embedding_text_count=int(
                    stage_metrics.get("embedding_text_count", 0)
                ),
            )
            session.add(metric)
            await session.flush()

            if status_code >= 500:
                session.add(
                    OperationAlert(
                        severity="error",
                        alert_type="server_error",
                        message=f"{method} {path} returned HTTP {status_code}",
                        tenant_id=tenant_id,
                        request_metric_id=metric.id,
                    )
                )
            else:
                latency_alert = _request_latency_alert(
                    method=method,
                    path=path,
                    route_class=route_class,
                    latency_ms=latency_ms,
                    ttft_ms=metric.ttft_ms,
                    warning_threshold_ms=warning_threshold,
                    critical_threshold_ms=critical_threshold,
                )
                if latency_alert is not None:
                    severity, alert_type, message = latency_alert
                    session.add(
                        OperationAlert(
                            severity=severity,
                            alert_type=alert_type,
                            message=message,
                            tenant_id=tenant_id,
                            request_metric_id=metric.id,
                        )
                    )
            await session.commit()
    except Exception:
        logger.warning("Unable to persist operations metric", exc_info=True)


def _request_latency_alert(
    *,
    method: str,
    path: str,
    route_class: str,
    latency_ms: float,
    ttft_ms: float | None,
    warning_threshold_ms: float,
    critical_threshold_ms: float | None,
) -> tuple[str, str, str] | None:
    """Build a route-aware latency alert, if the measured value crossed a threshold."""
    if route_class == "chat_stream":
        if ttft_ms is None or ttft_ms < warning_threshold_ms:
            return None
        return (
            "warning",
            "slow_ttft",
            (
                f"{method} {path} first token took {round(ttft_ms, 1)} ms "
                f"(threshold: {warning_threshold_ms} ms; "
                f"full stream: {round(latency_ms, 1)} ms)"
            ),
        )
    if (
        route_class == "chat"
        and critical_threshold_ms is not None
        and latency_ms >= critical_threshold_ms
    ):
        return (
            "error",
            "critical_slow_request",
            (
                f"{method} {path} took {round(latency_ms, 1)} ms "
                f"(critical threshold: {critical_threshold_ms} ms)"
            ),
        )
    if latency_ms >= warning_threshold_ms:
        return (
            "warning",
            "slow_request",
            (
                f"{method} {path} took {round(latency_ms, 1)} ms "
                f"(threshold: {warning_threshold_ms} ms)"
            ),
        )
    return None


def _request_thresholds(path: str) -> tuple[str, float, float | None]:
    """Return the alert class and thresholds for one public business route."""
    if path == f"{API_PREFIX}/chat":
        return (
            "chat",
            float(settings.ops_chat_warning_ms),
            float(settings.ops_chat_critical_ms),
        )
    if path == f"{API_PREFIX}/chat/stream":
        return (
            "chat_stream",
            float(settings.ops_stream_ttft_warning_ms),
            None,
        )
    return "ordinary", float(settings.ops_slow_request_ms), None




async def _record_dependency_alert(service: str, detail: str) -> None:
    """Persist one dependency alert per service during a short deduplication window."""
    message = f"{service} health check failed: {detail}"
    try:
        async with AsyncSessionLocal() as session:
            recent_alert = await session.scalar(
                select(OperationAlert.id)
                .where(
                    OperationAlert.alert_type == "dependency_unhealthy",
                    OperationAlert.message == message,
                    OperationAlert.created_at
                    >= datetime.now(timezone.utc) - timedelta(minutes=5),
                )
                .limit(1)
            )
            if recent_alert is None:
                session.add(
                    OperationAlert(
                        severity="error",
                        alert_type="dependency_unhealthy",
                        message=message,
                    )
                )
                await session.commit()
    except Exception:
        logger.warning("Unable to persist dependency alert", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """应用生命周期管理"""
    # 启动时执行
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    # 测试数据库连接
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("Database connection established")
    except Exception as e:
        logger.error(f"Failed to connect to database: {e}")

    yield

    # 关闭时执行
    logger.info(f"Shutting down {settings.app_name}")

    # 关闭数据库连接池
    await async_engine.dispose()
    await close_async_redis()
    logger.info("Database connection closed")


# 创建 FastAPI 应用实例
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="高性能分级记忆系统 - 为 LLM 应用提供可信、可追溯的长期记忆能力",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next):
    """Apply the configured limit to tenant-facing business endpoints."""
    if request.url.path not in TRACKED_BUSINESS_PATHS:
        return await call_next(request)

    identity = rate_limit_identity(
        request.headers.get("X-API-Key"),
        request.client.host if request.client else None,
    )
    result = await check_rate_limit(identity)
    if result is not None and not result.allowed:
        return JSONResponse(
            status_code=429,
            content={
                "detail": {
                    "error": "RateLimitExceeded",
                    "message": "请求过于频繁，请稍后重试",
                }
            },
            headers={
                "Retry-After": str(result.retry_after),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.reset_at),
            },
        )

    response = await call_next(request)
    if result is not None:
        response.headers["X-RateLimit-Limit"] = str(result.limit)
        response.headers["X-RateLimit-Remaining"] = str(result.remaining)
        response.headers["X-RateLimit-Reset"] = str(result.reset_at)
    return response


@app.middleware("http")
async def collect_business_request_metrics(request: Request, call_next):
    """Measure runtime tenant traffic without counting administrator page requests."""
    if request.url.path not in TRACKED_BUSINESS_PATHS:
        return await call_next(request)

    tenant_id = await _tenant_id_from_request(request)
    started_at = perf_counter()
    stage_metrics, metric_token = begin_request_metrics()
    try:
        response = await call_next(request)
    except Exception:
        reset_request_metrics(metric_token)
        await _persist_request_metric(
            tenant_id=tenant_id,
            method=request.method,
            path=request.url.path,
            status_code=500,
            latency_ms=(perf_counter() - started_at) * 1000,
            stage_metrics=stage_metrics,
        )
        raise

    if request.url.path == f"{API_PREFIX}/chat/stream":
        original_body_iterator = response.body_iterator

        async def measured_body_iterator():
            try:
                async for chunk in original_body_iterator:
                    yield chunk
            finally:
                await _persist_request_metric(
                    tenant_id=tenant_id,
                    method=request.method,
                    path=request.url.path,
                    status_code=response.status_code,
                    latency_ms=(perf_counter() - started_at) * 1000,
                    stage_metrics=stage_metrics,
                )

        response.body_iterator = measured_body_iterator()
        reset_request_metrics(metric_token)
        return response

    reset_request_metrics(metric_token)
    await _persist_request_metric(
        tenant_id=tenant_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=(perf_counter() - started_at) * 1000,
        stage_metrics=stage_metrics,
    )
    return response


# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """根路由 - API 信息"""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["Health"],
    summary="健康检查",
    description="检查服务及其依赖项的健康状态",
)
async def health_check(response: Response) -> HealthCheckResponse:
    """健康检查端点

    检查项:
    - 数据库连接
    - Redis 连接

    Returns:
        HealthCheckResponse: 健康检查结果
    """
    services = {}
    overall_status = "healthy"

    # 检查数据库连接
    try:
        start_time = time.time()
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        latency_ms = (time.time() - start_time) * 1000

        services["database"] = ServiceStatus(
            status="healthy",
            latency_ms=round(latency_ms, 2),
        )
        logger.debug(f"Database health check passed: {latency_ms:.2f}ms")

    except Exception as e:
        services["database"] = ServiceStatus(
            status="unhealthy",
            message=str(e),
        )
        overall_status = "unhealthy"
        logger.error(f"Database health check failed: {e}")

    # 检查 Redis 连接
    try:
        start_time = time.time()
        redis_client = aioredis.from_url(settings.redis_url_str)
        await redis_client.ping()
        await redis_client.aclose()
        latency_ms = (time.time() - start_time) * 1000

        services["redis"] = ServiceStatus(
            status="healthy",
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        services["redis"] = ServiceStatus(
            status="unhealthy",
            message=str(e),
        )
        # Redis 主要用于异步队列, 不可用时降级而非完全不可用
        if overall_status == "healthy":
            overall_status = "degraded"
        logger.warning(f"Redis health check failed: {e}")
        await _record_dependency_alert("redis", str(e))

    # 数据库是所有业务请求的硬依赖。返回非 2xx，Docker/负载均衡器才能
    # 真正识别不可用实例；Redis 故障仍保留 degraded 的降级服务能力。
    if overall_status == "unhealthy":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthCheckResponse(
        status=overall_status,
        version=settings.app_version,
        timestamp=datetime.utcnow(),
        services=services,
    )


# 注册路由
from mnemos.api.routes import admin, chat, evaluation, integrations, memories, ops, recall, stats, tenants, write

app.include_router(
    write.router,
    prefix=settings.api_prefix,
    tags=["Write"],
)

app.include_router(
    memories.router,
    prefix=settings.api_prefix,
    tags=["Memories"],
)

app.include_router(
    chat.router,
    prefix=settings.api_prefix,
    tags=["Chat"],
)

app.include_router(
    stats.router,
    prefix=settings.api_prefix,
    tags=["Stats"],
)

app.include_router(
    tenants.router,
    prefix=settings.api_prefix,
    tags=["Tenants"],
)

app.include_router(
    ops.router,
    prefix=settings.api_prefix,
    tags=["Operations"],
)
app.include_router(
    evaluation.router,
    prefix=settings.api_prefix,
    tags=["Evaluation"],
)

app.include_router(
    recall.router,
    prefix=settings.api_prefix,
    tags=["Recall"],
)

app.include_router(
    integrations.router,
    prefix=settings.api_prefix,
    tags=["Integrations"],
)

app.include_router(
    admin.router,
    tags=["Admin"],
)


