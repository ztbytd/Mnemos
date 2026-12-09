from mnemos.api import main
from mnemos.utils.performance_metrics import (
    begin_request_metrics,
    record_request_metrics,
    reset_request_metrics,
)


def test_request_thresholds_are_route_aware(monkeypatch) -> None:
    monkeypatch.setattr(main.settings, "ops_slow_request_ms", 2000)
    monkeypatch.setattr(main.settings, "ops_chat_warning_ms", 15000)
    monkeypatch.setattr(main.settings, "ops_chat_critical_ms", 30000)
    monkeypatch.setattr(main.settings, "ops_stream_ttft_warning_ms", 5000)

    assert main._request_thresholds("/api/v1/write") == (
        "ordinary",
        2000.0,
        None,
    )
    assert main._request_thresholds("/api/v1/chat") == (
        "chat",
        15000.0,
        30000.0,
    )
    assert main._request_thresholds("/api/v1/chat/stream") == (
        "chat_stream",
        5000.0,
        None,
    )


def test_latency_alerts_use_total_for_chat_and_ttft_for_stream() -> None:
    ordinary = main._request_latency_alert(
        method="POST",
        path="/api/v1/write",
        route_class="ordinary",
        latency_ms=2001,
        ttft_ms=None,
        warning_threshold_ms=2000,
        critical_threshold_ms=None,
    )
    chat_warning = main._request_latency_alert(
        method="POST",
        path="/api/v1/chat",
        route_class="chat",
        latency_ms=15000,
        ttft_ms=None,
        warning_threshold_ms=15000,
        critical_threshold_ms=30000,
    )
    chat_critical = main._request_latency_alert(
        method="POST",
        path="/api/v1/chat",
        route_class="chat",
        latency_ms=30000,
        ttft_ms=None,
        warning_threshold_ms=15000,
        critical_threshold_ms=30000,
    )
    fast_ttft_long_stream = main._request_latency_alert(
        method="POST",
        path="/api/v1/chat/stream",
        route_class="chat_stream",
        latency_ms=60000,
        ttft_ms=4999,
        warning_threshold_ms=5000,
        critical_threshold_ms=None,
    )
    slow_ttft = main._request_latency_alert(
        method="POST",
        path="/api/v1/chat/stream",
        route_class="chat_stream",
        latency_ms=60000,
        ttft_ms=5000,
        warning_threshold_ms=5000,
        critical_threshold_ms=None,
    )

    assert ordinary is not None and ordinary[:2] == ("warning", "slow_request")
    assert chat_warning is not None and chat_warning[:2] == (
        "warning",
        "slow_request",
    )
    assert chat_critical is not None and chat_critical[:2] == (
        "error",
        "critical_slow_request",
    )
    assert fast_ttft_long_stream is None
    assert slow_ttft is not None and slow_ttft[:2] == ("warning", "slow_ttft")


def test_request_stage_collector_ignores_absent_and_negative_values() -> None:
    metrics, token = begin_request_metrics()
    try:
        record_request_metrics(recall_ms=12.345, ttft_ms=None, l0_write_ms=-1)
    finally:
        reset_request_metrics(token)

    assert metrics == {"recall_ms": 12.35}
