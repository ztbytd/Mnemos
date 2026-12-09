"""Async chat write-back and memory-status behavior."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from mnemos.api.routes import chat as chat_routes
from mnemos.core.chat.service import ChatService


def _chat_result(event_id: str) -> dict:
    return {
        "reply": "好的",
        "used_memory": False,
        "recalled_memories": [],
        "injected_prompt_preview": "",
        "write_event_id": event_id,
        "extracted_memories": None,
        "extraction_queued": True,
        "memory_status": "pending",
        "latency_ms": {"recall": 0.0, "llm": 1.0, "total": 1.0},
        "token_usage": None,
    }


@pytest.mark.asyncio
async def test_chat_commits_before_immediate_dispatch(monkeypatch) -> None:
    event_id = str(uuid4())
    actions: list[str] = []

    class FakeSession:
        async def commit(self) -> None:
            actions.append("commit")

    class FakeChatService:
        def __init__(self, session) -> None:
            self.session = session

        async def chat_async(self, **kwargs):
            return _chat_result(event_id)

    async def fake_run_in_threadpool(function, *args):
        actions.append("dispatch")
        assert function is chat_routes.enqueue_extraction_task
        assert args == (event_id, "tenant-a", "user-a")

    monkeypatch.setattr(chat_routes, "ChatService", FakeChatService)
    monkeypatch.setattr(chat_routes, "run_in_threadpool", fake_run_in_threadpool)
    monkeypatch.setattr(chat_routes.settings, "testing", False)

    request = chat_routes.ChatRequest(
        tenant_id="tenant-a",
        user_id="user-a",
        message="我每周跑步",
    )
    result = await chat_routes.chat(request, db=FakeSession(), tenant=None)

    assert result["reply"] == "好的"
    assert actions == ["commit", "dispatch"]


@pytest.mark.asyncio
async def test_chat_returns_answer_when_immediate_dispatch_fails(monkeypatch) -> None:
    event_id = str(uuid4())

    class FakeSession:
        committed = False

        async def commit(self) -> None:
            self.committed = True

    class FakeChatService:
        def __init__(self, session) -> None:
            self.session = session

        async def chat_async(self, **kwargs):
            return _chat_result(event_id)

    async def fail_dispatch(function, *args):
        raise ConnectionError("broker unavailable")

    session = FakeSession()
    monkeypatch.setattr(chat_routes, "ChatService", FakeChatService)
    monkeypatch.setattr(chat_routes, "run_in_threadpool", fail_dispatch)
    monkeypatch.setattr(chat_routes.settings, "testing", False)

    result = await chat_routes.chat(
        chat_routes.ChatRequest(
            tenant_id="tenant-a",
            user_id="user-a",
            message="记住这件事",
        ),
        db=session,
        tenant=None,
    )

    assert session.committed
    assert result["reply"] == "好的"
    assert result["memory_status"] == "pending"


@pytest.mark.asyncio
async def test_chat_service_queues_async_extraction() -> None:
    user_event = SimpleNamespace(event_id=uuid4())
    assistant_event = SimpleNamespace(event_id=uuid4())
    service = ChatService.__new__(ChatService)
    service.session = object()
    service.has_api_key = True
    service.ingestion_service = SimpleNamespace(
        write_raw_event_async=AsyncMock(side_effect=[(user_event, True), (assistant_event, False)])
    )
    service._generate_reply = AsyncMock(return_value=("回复", None))
    result = await service.chat_async(
        tenant_id="tenant-a",
        user_id="user-a",
        message="我每周跑步",
        use_memory=False,
    )

    assert result["write_event_id"] == str(user_event.event_id)
    assert result["extraction_queued"] is True
    assert result["memory_status"] == "pending"


@pytest.mark.asyncio
async def test_memory_status_returns_completed_memories(monkeypatch) -> None:
    event_id = uuid4()
    memory_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        content={"role": "user"},
    )
    queue_task = SimpleNamespace(status="completed")
    memory = SimpleNamespace(
        id=7,
        memory_id=memory_id,
        content="用户每周跑步",
        memory_type="event",
        confidence=0.9,
        agent_id="default",
        valid_to=None,
        fact_time_scope="unknown",
        fact_valid_from=None,
        fact_valid_to=None,
    )

    class FakeRawEventRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            assert requested_event_id == event_id
            return event

    class FakeQueueRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return queue_task

    class FakeMemoryRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_source_event_async(self, requested_event_id, tenant_id, user_id):
            assert (requested_event_id, tenant_id, user_id) == (
                event_id,
                "tenant-a",
                "user-a",
            )
            return [memory]

    monkeypatch.setattr(chat_routes, "RawEventRepository", FakeRawEventRepository)
    monkeypatch.setattr(chat_routes, "ExtractionQueueRepository", FakeQueueRepository)
    monkeypatch.setattr(chat_routes, "StructuredMemoryRepository", FakeMemoryRepository)

    result = await chat_routes.get_memory_status(
        event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        db=object(),
        tenant=None,
    )

    assert result.status == "completed"
    assert result.memory_count == 1
    assert result.memories[0].memory_id == str(memory_id)
    assert result.memories[0].fact_time_scope == "unknown"


@pytest.mark.asyncio
async def test_memory_status_reports_retraction_without_presenting_old_fact_as_new(
    monkeypatch,
) -> None:
    event_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        content={"role": "user"},
    )
    old_memory = SimpleNamespace(
        id=7,
        memory_id=uuid4(),
        content="用户仍种着旧植物",
        memory_type="fact",
        confidence=0.9,
        agent_id="default",
        valid_to=object(),
    )

    class FakeRawEventRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return event

    class FakeQueueRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return SimpleNamespace(status="completed")

    class FakeMemoryRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_source_event_async(self, *args):
            return [old_memory]

    monkeypatch.setattr(chat_routes, "RawEventRepository", FakeRawEventRepository)
    monkeypatch.setattr(chat_routes, "ExtractionQueueRepository", FakeQueueRepository)
    monkeypatch.setattr(chat_routes, "StructuredMemoryRepository", FakeMemoryRepository)

    result = await chat_routes.get_memory_status(
        event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        db=object(),
        tenant=None,
    )

    assert result.status == "retracted"
    assert result.memory_count == 0
    assert result.retracted_count == 1
    assert result.memories == []


@pytest.mark.parametrize(
    ("queue_status", "expected_status"),
    [
        (None, "skipped"),
        ("pending", "pending"),
        ("processing", "processing"),
        ("failed", "failed"),
        ("completed", "skipped"),
    ],
)
@pytest.mark.asyncio
async def test_memory_status_maps_queue_state_without_internal_errors(
    monkeypatch, queue_status, expected_status
) -> None:
    event_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        content={"role": "user"},
    )
    queue_task = (
        None
        if queue_status is None
        else SimpleNamespace(status=queue_status, error_message="secret traceback")
    )

    class FakeRawEventRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return event

    class FakeQueueRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return queue_task

    class FakeMemoryRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_source_event_async(self, *args):
            return []

    monkeypatch.setattr(chat_routes, "RawEventRepository", FakeRawEventRepository)
    monkeypatch.setattr(chat_routes, "ExtractionQueueRepository", FakeQueueRepository)
    monkeypatch.setattr(chat_routes, "StructuredMemoryRepository", FakeMemoryRepository)

    result = await chat_routes.get_memory_status(
        event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        db=object(),
        tenant=None,
    )

    assert result.status == expected_status
    assert result.memory_count == 0
    assert "secret traceback" not in result.message


@pytest.mark.asyncio
async def test_memory_status_hides_other_users_events(monkeypatch) -> None:
    event_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-b",
        agent_id="default",
        content={"role": "user"},
    )

    class FakeRawEventRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return event

    monkeypatch.setattr(chat_routes, "RawEventRepository", FakeRawEventRepository)

    with pytest.raises(HTTPException) as exc_info:
        await chat_routes.get_memory_status(
            event_id,
            tenant_id="tenant-a",
            user_id="user-a",
            agent_id="default",
            db=object(),
            tenant=None,
        )

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_memory_status_hides_other_agents_events(monkeypatch) -> None:
    event_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="agent-b",
        content={"role": "user"},
    )

    class FakeRawEventRepository:
        def __init__(self, session) -> None:
            pass

        async def get_by_event_id_async(self, requested_event_id):
            return event

    monkeypatch.setattr(chat_routes, "RawEventRepository", FakeRawEventRepository)

    with pytest.raises(HTTPException) as exc_info:
        await chat_routes.get_memory_status(
            event_id,
            tenant_id="tenant-a",
            user_id="user-a",
            agent_id="agent-a",
            db=object(),
            tenant=None,
        )

    assert exc_info.value.status_code == 404
