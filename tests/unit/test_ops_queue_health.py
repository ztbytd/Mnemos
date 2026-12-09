from mnemos.api.routes.ops import queue_health


def test_queue_health_is_error_when_terminal_failures_exist() -> None:
    state, message = queue_health(
        failed=2,
        pending=0,
        processing=0,
        oldest_pending_seconds=None,
        oldest_processing_seconds=None,
    )

    assert state == "error"
    assert "2" in message


def test_queue_health_warns_for_stale_pending_work(monkeypatch) -> None:
    monkeypatch.setattr(
        "mnemos.api.routes.ops.settings.ops_queue_pending_warning_seconds", 120
    )
    state, _ = queue_health(
        failed=0,
        pending=1,
        processing=0,
        oldest_pending_seconds=121,
        oldest_processing_seconds=None,
    )

    assert state == "warning"


def test_queue_health_distinguishes_busy_from_idle() -> None:
    busy, _ = queue_health(
        failed=0,
        pending=1,
        processing=1,
        oldest_pending_seconds=1,
        oldest_processing_seconds=1,
    )
    healthy, _ = queue_health(
        failed=0,
        pending=0,
        processing=0,
        oldest_pending_seconds=None,
        oldest_processing_seconds=None,
    )

    assert busy == "busy"
    assert healthy == "healthy"
