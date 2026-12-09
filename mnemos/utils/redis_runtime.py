"""Shared Redis clients for API runtime features and Celery workers."""

from __future__ import annotations

from redis import Redis
from redis.asyncio import Redis as AsyncRedis

from mnemos.config.settings import settings

_async_client: AsyncRedis | None = None
_sync_client: Redis | None = None


def get_async_redis() -> AsyncRedis:
    """Return one decoded async Redis client per process."""
    global _async_client
    if _async_client is None:
        _async_client = AsyncRedis.from_url(
            settings.redis_url_str,
            decode_responses=True,
        )
    return _async_client


def get_sync_redis() -> Redis:
    """Return one decoded sync Redis client per worker process."""
    global _sync_client
    if _sync_client is None:
        _sync_client = Redis.from_url(
            settings.redis_url_str,
            decode_responses=True,
        )
    return _sync_client


async def close_async_redis() -> None:
    """Close the process-wide async client during API shutdown."""
    global _async_client
    if _async_client is not None:
        await _async_client.aclose()
        _async_client = None
