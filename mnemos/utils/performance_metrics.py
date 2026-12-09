"""Lightweight request-local performance metric collection.

The middleware owns the mutable mapping and persists it after the response.
Keeping only numbers in this context avoids coupling core services to FastAPI.
"""

from contextvars import ContextVar, Token
from typing import Any


_request_metrics: ContextVar[dict[str, float] | None] = ContextVar(
    "request_performance_metrics",
    default=None,
)


def begin_request_metrics() -> tuple[dict[str, float], Token[Any]]:
    """Start one request-local collector and return its reset token."""
    metrics: dict[str, float] = {}
    return metrics, _request_metrics.set(metrics)


def reset_request_metrics(token: Token[Any]) -> None:
    """Restore the previous request-local collector."""
    _request_metrics.reset(token)


def record_request_metrics(**metrics: float | int | None) -> None:
    """Add finite, non-negative stage values to the active request."""
    current = _request_metrics.get()
    if current is None:
        return
    for key, value in metrics.items():
        if value is None:
            continue
        numeric = float(value)
        if numeric >= 0:
            current[key] = round(numeric, 2)


def accumulate_request_metrics(**metrics: float | int | None) -> None:
    """Add counters or durations to existing request-local values."""
    current = _request_metrics.get()
    if current is None:
        return
    for key, value in metrics.items():
        if value is None:
            continue
        numeric = float(value)
        if numeric >= 0:
            current[key] = round(current.get(key, 0.0) + numeric, 2)
