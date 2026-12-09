"""Reliable publication behavior for extraction tasks."""

from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemos.tasks import extraction


class FakeSession:
    def __init__(self) -> None:
        self.commit_count = 0
        self.closed = False

    def commit(self) -> None:
        self.commit_count += 1

    def close(self) -> None:
        self.closed = True


def test_enqueue_records_dispatch_only_after_publish(monkeypatch) -> None:
    session = FakeSession()
    event_id = uuid4()
    task = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        status="pending",
        last_dispatched_at=None,
        dispatch_count=0,
    )

    class FakeRepository:
        def __init__(self, db) -> None:
            assert db is session

        def get_by_event_id(self, requested_event_id):
            assert requested_event_id == event_id
            return task

    def publish(requested_event_id, tenant_id, user_id) -> None:
        assert requested_event_id == event_id
        assert (tenant_id, user_id) == ("tenant-a", "user-a")
        assert task.last_dispatched_at is None
        assert task.dispatch_count == 0

    monkeypatch.setattr(extraction, "SessionLocal", lambda: session)
    monkeypatch.setattr(extraction, "ExtractionQueueRepository", FakeRepository)
    monkeypatch.setattr(extraction, "_publish_extraction", publish)

    extraction.enqueue_extraction_task(str(event_id), "tenant-a", "user-a")

    assert task.last_dispatched_at is not None
    assert task.dispatch_count == 1
    assert session.commit_count == 1
    assert session.closed


def test_enqueue_publish_failure_remains_immediately_recoverable(monkeypatch) -> None:
    session = FakeSession()
    event_id = uuid4()
    task = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        status="pending",
        last_dispatched_at=None,
        dispatch_count=0,
    )

    class FakeRepository:
        def __init__(self, db) -> None:
            pass

        def get_by_event_id(self, requested_event_id):
            return task

    def fail_publish(*args) -> None:
        raise ConnectionError("broker unavailable")

    monkeypatch.setattr(extraction, "SessionLocal", lambda: session)
    monkeypatch.setattr(extraction, "ExtractionQueueRepository", FakeRepository)
    monkeypatch.setattr(extraction, "_publish_extraction", fail_publish)

    with pytest.raises(ConnectionError):
        extraction.enqueue_extraction_task(str(event_id), "tenant-a", "user-a")

    assert task.last_dispatched_at is None
    assert task.dispatch_count == 0
    assert session.commit_count == 0
    assert session.closed


def test_ordering_republish_failure_clears_dispatch_time(monkeypatch) -> None:
    session = FakeSession()
    previous_dispatch = datetime.utcnow()
    task = SimpleNamespace(
        event_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        status="processing",
        started_at=datetime.utcnow(),
        last_dispatched_at=previous_dispatch,
        dispatch_count=2,
    )

    def fail_publish(*args) -> None:
        raise ConnectionError("broker unavailable")

    monkeypatch.setattr(extraction, "_publish_extraction", fail_publish)

    with pytest.raises(ConnectionError):
        extraction._republish_previous_task(session, task)

    assert task.status == "pending"
    assert task.started_at is None
    assert task.last_dispatched_at is None
    assert task.dispatch_count == 2
    assert session.commit_count == 1


def test_recovery_retries_failed_publication_on_next_scan(monkeypatch) -> None:
    task = SimpleNamespace(
        event_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        status="pending",
        started_at=None,
        error_message=None,
        last_dispatched_at=None,
        dispatch_count=0,
    )
    sessions: list[FakeSession] = []
    publish_attempts = 0

    class FakeScalars:
        def __iter__(self):
            return iter([task])

    class FakeResult:
        def scalars(self):
            return FakeScalars()

    class FakeRecoverySession(FakeSession):
        def execute(self, statement):
            return FakeResult()

    def session_factory():
        session = FakeRecoverySession()
        sessions.append(session)
        return session

    def publish(*args) -> None:
        nonlocal publish_attempts
        publish_attempts += 1
        if publish_attempts == 1:
            raise ConnectionError("broker unavailable")

    monkeypatch.setattr(extraction, "SessionLocal", session_factory)
    monkeypatch.setattr(extraction, "_publish_extraction", publish)

    first = extraction.recover_extraction_tasks.run()
    assert first == {"status": "success", "scanned": 1, "published": 0}
    assert task.last_dispatched_at is None
    assert task.dispatch_count == 0

    second = extraction.recover_extraction_tasks.run()
    assert second == {"status": "success", "scanned": 1, "published": 1}
    assert task.last_dispatched_at is not None
    assert task.dispatch_count == 1
    assert publish_attempts == 2
    assert all(session.closed for session in sessions)


def test_user_lock_key_is_stable_and_tenant_scoped() -> None:
    assert extraction._user_lock_key("tenant-a", "user-a") == extraction._user_lock_key(
        "tenant-a", "user-a"
    )
    assert extraction._user_lock_key("tenant-a", "user-a") != extraction._user_lock_key(
        "tenant-b", "user-a"
    )
    assert -(2**63) <= extraction._user_lock_key("tenant-a", "user-a") < 2**63


def test_retryable_failure_stays_pending_to_preserve_order() -> None:
    assert extraction._failure_state(1, 3) == "pending"
    assert extraction._failure_state(2, 3) == "pending"
    assert extraction._failure_state(3, 3) == "failed"
