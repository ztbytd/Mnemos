"""Redis-backed fixed-window rate limiting for public business endpoints."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass

from mnemos.config.settings import settings
from mnemos.utils.redis_runtime import get_async_redis

logger = logging.getLogger(__name__)

RATE_PATTERN = re.compile(r"^(?P<count>[1-9]\d*)/(?P<unit>second|minute|hour|day)s?$")
UNIT_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}

INCREMENT_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
return {current, ttl}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int
    reset_at: int


def parse_rate_limit(value: str) -> tuple[int, int]:
    """Parse settings such as ``100/minute`` into count and window seconds."""
    match = RATE_PATTERN.fullmatch(value.strip().lower())
    if not match:
        raise ValueError(
            "API_RATE_LIMIT must look like 100/minute, 10/second, 1000/hour or 5000/day"
        )
    return int(match.group("count")), UNIT_SECONDS[match.group("unit")]


def rate_limit_identity(api_key: str | None, client_host: str | None) -> str:
    """Hash credentials so Redis keys never contain an API key or raw IP address."""
    source = f"key:{api_key}" if api_key else f"ip:{client_host or 'unknown'}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:32]


async def check_rate_limit(identity: str) -> RateLimitResult | None:
    """Return None when disabled/unavailable so Redis cannot take the API down."""
    if settings.testing:
        return None
    try:
        limit, window = parse_rate_limit(settings.api_rate_limit)
        bucket = int(time.time()) // window
        key = f"mnemos:rate:v1:{identity}:{bucket}"
        current, ttl = await get_async_redis().eval(
            INCREMENT_SCRIPT,
            1,
            key,
            window + 1,
        )
        current = int(current)
        ttl = max(1, int(ttl))
        return RateLimitResult(
            allowed=current <= limit,
            limit=limit,
            remaining=max(0, limit - current),
            retry_after=ttl,
            reset_at=int(time.time()) + ttl,
        )
    except Exception:
        logger.warning("Rate limit check failed; request allowed", exc_info=True)
        return None
