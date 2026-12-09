"""Redis-backed cache for fully assembled recall responses."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Mapping

from mnemos.config.settings import settings
from mnemos.utils.redis_runtime import get_async_redis, get_sync_redis

logger = logging.getLogger(__name__)

CACHE_NAMESPACE = "mnemos:recall:v3"


def _scope_digest(tenant_id: str, user_id: str) -> str:
    value = f"{tenant_id}\0{user_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:32]


def _scope_pattern(tenant_id: str, user_id: str) -> str:
    return f"{CACHE_NAMESPACE}:{_scope_digest(tenant_id, user_id)}:*"


def build_recall_cache_key(
    tenant_id: str,
    user_id: str,
    request_payload: Mapping[str, Any],
) -> str:
    """Build a stable key without exposing tenant data or query text in Redis keys."""
    serialized = json.dumps(
        request_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    query_digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{CACHE_NAMESPACE}:{_scope_digest(tenant_id, user_id)}:{query_digest}"


async def get_cached_recall(
    tenant_id: str,
    user_id: str,
    request_payload: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Read one cached response; Redis failures degrade to a normal cache miss."""
    if not settings.enable_query_cache or settings.testing or settings.cache_ttl <= 0:
        return None
    key = build_recall_cache_key(tenant_id, user_id, request_payload)
    try:
        value = await get_async_redis().get(key)
        if value is None:
            return None
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        logger.warning("Recall cache read failed", exc_info=True)
        return None


async def set_cached_recall(
    tenant_id: str,
    user_id: str,
    request_payload: Mapping[str, Any],
    response_payload: Mapping[str, Any],
) -> None:
    """Cache one response for the configured TTL without failing the request."""
    if not settings.enable_query_cache or settings.testing or settings.cache_ttl <= 0:
        return
    key = build_recall_cache_key(tenant_id, user_id, request_payload)
    value = json.dumps(response_payload, ensure_ascii=False, separators=(",", ":"), default=str)
    try:
        await get_async_redis().set(key, value, ex=settings.cache_ttl)
    except Exception:
        logger.warning("Recall cache write failed", exc_info=True)


async def invalidate_recall_cache(tenant_id: str, user_id: str) -> int:
    """Delete cached queries for exactly one tenant/user scope using SCAN."""
    if not settings.enable_query_cache or settings.testing:
        return 0
    try:
        client = get_async_redis()
        keys = [key async for key in client.scan_iter(match=_scope_pattern(tenant_id, user_id))]
        return int(await client.delete(*keys)) if keys else 0
    except Exception:
        logger.warning("Recall cache invalidation failed", exc_info=True)
        return 0


def invalidate_recall_cache_sync(tenant_id: str, user_id: str) -> int:
    """Synchronous invalidation for Celery workers."""
    if not settings.enable_query_cache or settings.testing:
        return 0
    try:
        client = get_sync_redis()
        keys = list(client.scan_iter(match=_scope_pattern(tenant_id, user_id)))
        return int(client.delete(*keys)) if keys else 0
    except Exception:
        logger.warning("Recall cache invalidation failed in worker", exc_info=True)
        return 0
