"""Streaming chat protocol, persistence, and provider behavior."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mnemos.api.routes import chat as chat_routes
from mnemos.core.chat import service as service_module
from mnemos.core.chat.service import ChatService, ChatStreamContext
from mnemos.core.retrieval.intent import QueryIntent
from mnemos.utils.performance_metrics import (
    begin_request_metrics,
    reset_request_metrics,
)


def _decode_sse(frame: str) -> tuple[str, dict]:
    lines = frame.strip().splitlines()
    event = lines[0].removeprefix("event: ")
    data = json.loads(lines[1].removeprefix("data: "))
    return event, data


def _chat_result(event_id: str) -> dict:
    return {
        "reply": "完整回复",
        "used_memory": False,
        "recalled_memories": [],
        "injected_prompt_preview": "",
        "write_event_id": event_id,
        "extracted_memories": None,
        "extraction_queued": True,
        "memory_status": "pending",
        "latency_ms": {"recall": 1.0, "llm": 2.0, "total": 3.0},
        "token_usage": {"prompt": 4, "completion": 2},
    }


def test_sse_encodes_historical_memory_timestamp() -> None:
    valid_to = datetime(2026, 9, 23, 8, 30, tzinfo=UTC)

    event, payload = _decode_sse(
        chat_routes._sse(
            "meta",
            {
                "recalled_memories": [
                    {
                        "content": "用户以前在阳台种薄荷",
                        "valid_to": valid_to,
                    }
                ]
            },
        )
    )

    assert event == "meta"
    assert payload["recalled_memories"][0]["valid_to"] == valid_to.isoformat()


def test_prompt_uses_generic_memory_context() -> None:
    service = ChatService.__new__(ChatService)
    recalled = [
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="profile",
                content="角色姓名是叶良辰",
                confidence=0.98,
            )
        )
    ]

    system_prompt, preview = service._build_system_prompt(recalled)

    assert "角色姓名是叶良辰" in preview
    assert "候选记忆证据" in system_prompt
    assert "抽取置信度" not in preview
    assert "记录未撤销" in preview
    assert "未提供明确时间" in preview


def test_history_intent_guides_complete_version_summary() -> None:
    service = ChatService.__new__(ChatService)
    recalled = [
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="fact",
                content="旧版本事实",
                confidence=0.98,
                valid_to=datetime(2026, 9, 23, tzinfo=UTC),
            )
        ),
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="fact",
                content="当前版本事实",
                confidence=0.99,
                valid_to=None,
            )
        ),
    ]

    system_prompt, preview = service._build_system_prompt(
        recalled,
        intent=QueryIntent.HISTORY,
    )

    assert "结构化意图是历史回顾" in system_prompt
    assert "区分旧状态与最后已知的新状态" in system_prompt
    assert "记录已失效" in preview
    assert "旧版本事实" in preview
    assert "当前版本事实" in preview


def test_prompt_does_not_confuse_retained_past_fact_with_current_state() -> None:
    service = ChatService.__new__(ChatService)
    recalled = [
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="preference",
                content="用户过去偏好方案甲",
                confidence=0.99,
                valid_to=None,
                fact_time_scope="past",
            )
        ),
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="preference",
                content="用户当前偏好方案乙",
                confidence=0.80,
                valid_to=None,
                fact_time_scope="current",
            )
        ),
    ]

    prompt, preview = service._build_system_prompt(recalled)

    assert "记录未撤销; 过去事实" in preview
    assert "记录未撤销; 陈述时的当前状态" in preview
    from mnemos.core.review_examples import RECORDED_STATE_RULES
    assert RECORDED_STATE_RULES in prompt
    assert "A past-only record cannot establish current state" in prompt
    assert "抽取置信度" not in prompt


def test_prompt_preserves_plan_without_inventing_event_time() -> None:
    service = ChatService.__new__(ChatService)
    recalled = [
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="fact",
                content="银杏模块计划交付到长沙",
                valid_to=None,
                fact_time_scope=None,
                assertion_status="planned",
                event_time_from=None,
                event_time_to=None,
            )
        )
    ]

    prompt, preview = service._build_system_prompt(recalled)

    assert "计划，尚不代表已经发生" in preview
    assert "事件始于" not in preview
    assert "不能仅因它们的时间描述不同就断开关系" in prompt


@pytest.mark.asyncio
async def test_stream_orders_meta_deltas_and_durable_done(monkeypatch) -> None:
    event_id = str(uuid4())
    actions: list[str] = []

    class FakeSession:
        commit_count = 0

        async def commit(self) -> None:
            self.commit_count += 1
            actions.append(
                "commit-user" if self.commit_count == 1 else "commit-assistant"
            )

        async def rollback(self) -> None:
            actions.append("rollback")

    context = SimpleNamespace(
        write_event_id=event_id,
        extraction_queued=True,
        memory_status="pending",
    )

    class FakeService:
        async def prepare_stream_async(self, **kwargs):
            actions.append("prepare")
            return context

        def serialize_stream_meta(self, prepared):
            assert prepared is context
            return {
                "session_id": None,
                "write_event_id": event_id,
                "used_memory": False,
                "recalled_memories": [],
                "injected_prompt_preview": "",
                "extraction_queued": True,
                "memory_status": "pending",
                "latency_ms": {"recall": 1.0},
            }

        async def generate_reply_stream(self, prepared):
            assert prepared is context
            yield {"type": "delta", "text": "完整"}
            yield {"type": "delta", "text": "回复"}
            yield {
                "type": "complete",
                "reply": "完整回复",
                "token_usage": {"prompt": 4, "completion": 2},
                "llm_ms": 2.0,
            }

        async def complete_stream_async(self, prepared, **kwargs):
            assert prepared is context
            assert kwargs["reply"] == "完整回复"
            actions.append("write-assistant")
            return _chat_result(event_id)

    async def fake_run_in_threadpool(function, *args):
        assert function is chat_routes.enqueue_extraction_task
        assert args == (event_id, "tenant-a", "user-a")
        actions.append("dispatch")

    monkeypatch.setattr(chat_routes, "run_in_threadpool", fake_run_in_threadpool)
    monkeypatch.setattr(chat_routes.settings, "testing", False)

    request = chat_routes.ChatRequest(
        tenant_id="tenant-a",
        user_id="user-a",
        message="请记住我的安排",
    )
    frames = [
        frame
        async for frame in chat_routes._chat_event_stream(
            request=request,
            db=FakeSession(),
            service=FakeService(),
        )
    ]
    decoded = [_decode_sse(frame) for frame in frames]

    assert [event for event, _data in decoded] == [
        "meta",
        "delta",
        "delta",
        "done",
    ]
    assert decoded[0][1]["write_event_id"] == event_id
    assert decoded[-1][1]["reply"] == "完整回复"
    assert actions == [
        "prepare",
        "commit-user",
        "dispatch",
        "write-assistant",
        "commit-assistant",
    ]


@pytest.mark.asyncio
async def test_closing_stream_before_completion_never_writes_assistant(
    monkeypatch,
) -> None:
    event_id = str(uuid4())
    actions: list[str] = []

    class FakeSession:
        async def commit(self) -> None:
            actions.append("commit-user")

        async def rollback(self) -> None:
            actions.append("rollback")

    context = SimpleNamespace(
        write_event_id=event_id,
        extraction_queued=False,
        memory_status="skipped",
    )

    class FakeService:
        async def prepare_stream_async(self, **kwargs):
            return context

        def serialize_stream_meta(self, prepared):
            return {"write_event_id": event_id, "memory_status": "skipped"}

        async def generate_reply_stream(self, prepared):
            yield {"type": "delta", "text": "部分"}
            yield {
                "type": "complete",
                "reply": "部分回复",
                "token_usage": None,
                "llm_ms": 2.0,
            }

        async def complete_stream_async(self, prepared, **kwargs):
            actions.append("write-assistant")
            return _chat_result(event_id)

    monkeypatch.setattr(chat_routes.settings, "testing", True)
    iterator = chat_routes._chat_event_stream(
        request=chat_routes.ChatRequest(
            tenant_id="tenant-a",
            user_id="user-a",
            message="测试中断",
        ),
        db=FakeSession(),
        service=FakeService(),
    )

    assert _decode_sse(await anext(iterator))[0] == "meta"
    assert _decode_sse(await anext(iterator)) == ("delta", {"text": "部分"})
    await iterator.aclose()

    assert actions == ["commit-user"]
    assert "write-assistant" not in actions


@pytest.mark.asyncio
async def test_generation_failure_emits_safe_error_without_assistant_write(
    monkeypatch,
) -> None:
    event_id = str(uuid4())
    actions: list[str] = []

    class FakeSession:
        async def commit(self) -> None:
            actions.append("commit-user")

        async def rollback(self) -> None:
            actions.append("rollback")

    context = SimpleNamespace(
        write_event_id=event_id,
        extraction_queued=False,
        memory_status="skipped",
    )

    class FakeService:
        async def prepare_stream_async(self, **kwargs):
            return context

        def serialize_stream_meta(self, prepared):
            return {"write_event_id": event_id, "memory_status": "skipped"}

        async def generate_reply_stream(self, prepared):
            yield {"type": "delta", "text": "部分"}
            raise RuntimeError("provider secret")

        async def complete_stream_async(self, prepared, **kwargs):
            actions.append("write-assistant")
            return _chat_result(event_id)

    monkeypatch.setattr(chat_routes.settings, "testing", True)
    frames = [
        frame
        async for frame in chat_routes._chat_event_stream(
            request=chat_routes.ChatRequest(
                tenant_id="tenant-a",
                user_id="user-a",
                message="测试失败",
            ),
            db=FakeSession(),
            service=FakeService(),
        )
    ]
    decoded = [_decode_sse(frame) for frame in frames]

    assert [event for event, _data in decoded] == ["meta", "delta", "error"]
    assert decoded[-1][1]["recoverable"] is True
    assert "provider secret" not in decoded[-1][1]["message"]
    assert actions == ["commit-user", "rollback"]
    assert "write-assistant" not in actions


class FakeProviderStream:
    def __init__(self, chunks) -> None:
        self.chunks = chunks
        self.closed = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self.chunks:
            yield chunk

    async def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("chat_base_url", "chat_key", "expected"),
    [
        ("", "", ("chat-model", "https://general.example/v1", "general-key")),
        ("https://chat.example/v1", "chat-key", ("chat-model", "https://chat.example/v1", "chat-key")),
        ("https://chat.example/v1", "", ("extraction-model", "https://general.example/v1", "general-key")),
    ],
)
def test_chat_provider_is_independent_of_intent_configuration(
    monkeypatch, chat_base_url, chat_key, expected
) -> None:
    settings = service_module.settings
    monkeypatch.setattr(settings, "chat_model", "chat-model")
    monkeypatch.setattr(settings, "chat_base_url", chat_base_url)
    monkeypatch.setattr(settings, "chat_api_key", chat_key)
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "intent_model", "intent-model")
    monkeypatch.setattr(settings, "openai_base_url", "https://general.example/v1")
    monkeypatch.setattr(settings, "openai_api_key", "general-key")
    monkeypatch.setattr(settings, "intent_base_url", "https://intent.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "intent-key")

    assert ChatService._chat_provider() == expected


@pytest.mark.asyncio
async def test_provider_stream_uses_chat_model_and_credentials(monkeypatch) -> None:
    settings = service_module.settings
    monkeypatch.setattr(settings, "chat_model", "chat-model")
    monkeypatch.setattr(settings, "chat_base_url", "https://chat.example/v1")
    monkeypatch.setattr(settings, "chat_api_key", "chat-key")
    provider_stream = FakeProviderStream(
        [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="回答"))], usage=None)]
    )
    create = AsyncMock(return_value=provider_stream)
    client_options = {}

    def fake_client(**kwargs):
        client_options.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(service_module, "AsyncOpenAI", fake_client)
    service = ChatService.__new__(ChatService)
    service.has_api_key = True
    context = ChatStreamContext(
        tenant_id="tenant-a",
        user_id="user-a",
        message="问题",
        session_id=None,
        history=None,
        started_at=0.0,
        system_prompt="system",
        recalled=[],
        injected_preview="",
        recall_ms=0.0,
        write_event_id=None,
        extraction_queued=False,
        memory_status=None,
    )

    updates = [update async for update in service.generate_reply_stream(context)]

    assert client_options["base_url"] == "https://chat.example/v1"
    assert client_options["api_key"] == "chat-key"
    assert create.await_args.kwargs["model"] == "chat-model"
    assert updates[-1]["reply"] == "回答"


@pytest.mark.asyncio
async def test_provider_stream_accumulates_real_deltas_and_usage(monkeypatch) -> None:
    usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
    provider_stream = FakeProviderStream(
        [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="你"))],
                usage=None,
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="好"))],
                usage=None,
            ),
            SimpleNamespace(choices=[], usage=usage),
        ]
    )
    create = AsyncMock(return_value=provider_stream)
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    recorded: list[dict] = []
    monkeypatch.setattr(service_module, "AsyncOpenAI", lambda **kwargs: fake_client)
    monkeypatch.setattr(
        service_module,
        "record_model_usage",
        lambda **kwargs: recorded.append(kwargs),
    )

    service = ChatService.__new__(ChatService)
    service.has_api_key = True
    context = ChatStreamContext(
        tenant_id="tenant-a",
        user_id="user-a",
        message="问候",
        session_id=None,
        history=None,
        started_at=0.0,
        system_prompt="system",
        recalled=[],
        injected_preview="",
        recall_ms=1.0,
        write_event_id=None,
        extraction_queued=False,
        memory_status=None,
    )

    request_metrics, token = begin_request_metrics()
    try:
        updates = [update async for update in service.generate_reply_stream(context)]
    finally:
        reset_request_metrics(token)

    assert updates[:2] == [
        {"type": "delta", "text": "你"},
        {"type": "delta", "text": "好"},
    ]
    assert updates[-1]["reply"] == "你好"
    assert updates[-1]["token_usage"] == {"prompt": 7, "completion": 3}
    assert provider_stream.closed
    assert create.await_args.kwargs["stream"] is True
    assert create.await_args.kwargs["stream_options"] == {"include_usage": True}
    assert recorded == [{"kind": "chat", "prompt_tokens": 7, "completion_tokens": 3}]
    assert context.ttft_ms is not None
    assert request_metrics["ttft_ms"] == context.ttft_ms


@pytest.mark.asyncio
async def test_closing_reply_generator_closes_provider_stream(monkeypatch) -> None:
    provider_stream = FakeProviderStream(
        [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="部分"))],
                usage=None,
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="未发送"))],
                usage=None,
            ),
        ]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=provider_stream))
        )
    )
    monkeypatch.setattr(service_module, "AsyncOpenAI", lambda **kwargs: fake_client)

    service = ChatService.__new__(ChatService)
    service.has_api_key = True
    context = ChatStreamContext(
        tenant_id="tenant-a",
        user_id="user-a",
        message="中断",
        session_id=None,
        history=None,
        started_at=0.0,
        system_prompt="system",
        recalled=[],
        injected_preview="",
        recall_ms=0.0,
        write_event_id=None,
        extraction_queued=False,
        memory_status=None,
    )
    iterator = service.generate_reply_stream(context)

    assert await anext(iterator) == {"type": "delta", "text": "部分"}
    await iterator.aclose()

    assert provider_stream.closed
