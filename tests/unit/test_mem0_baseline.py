"""Unit tests for the pinned Mem0 OSS evaluation wrapper."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluation.baselines.mem0_service import app as wrapper
from evaluation.baselines.mem0_service.app import (
    UsageMeter,
    _upstream_for_endpoint,
    extract_rows,
    mem0_user_scope,
    source_event_ids,
)


def test_mem0_routes_llm_and_embeddings_to_separate_providers(monkeypatch) -> None:
    monkeypatch.setenv("MEM0_UPSTREAM_LLM_BASE_URL", "https://www.micuapi.ai/v1/")
    monkeypatch.setenv("MEM0_UPSTREAM_LLM_API_KEY", "micu-test-key")
    monkeypatch.setenv("MEM0_UPSTREAM_EMBEDDING_BASE_URL", "https://aihubmix.com/v1/")
    monkeypatch.setenv("MEM0_UPSTREAM_EMBEDDING_API_KEY", "aihubmix-key")

    assert _upstream_for_endpoint("chat/completions") == (
        "https://www.micuapi.ai/v1", "micu-test-key"
    )
    assert _upstream_for_endpoint("embeddings") == (
        "https://aihubmix.com/v1", "aihubmix-key"
    )


def test_mem0_user_scope_is_stable_and_tenant_isolated() -> None:
    assert mem0_user_scope("tenant-a", "user-1") == mem0_user_scope(
        "tenant-a", "user-1"
    )
    assert mem0_user_scope("tenant-a", "user-1") != mem0_user_scope(
        "tenant-b", "user-1"
    )


def test_usage_meter_uses_actual_chat_and_embedding_usage() -> None:
    meter = UsageMeter()
    before = meter.snapshot()
    meter.record(
        "chat/completions",
        {"usage": {"prompt_tokens": 11, "completion_tokens": 4}},
    )
    meter.record(
        "embeddings",
        {"usage": {"prompt_tokens": 7, "total_tokens": 7}},
    )

    delta = meter.snapshot().subtract(before)
    assert delta.llm_calls == 1
    assert delta.embedding_calls == 1
    assert delta.prompt_tokens == 11
    assert delta.completion_tokens == 4
    assert delta.embedding_tokens == 7
    assert delta.missing_usage_calls == 0


def test_usage_meter_marks_missing_provider_usage() -> None:
    meter = UsageMeter()
    meter.record("embeddings", {"data": []})
    meter.record("chat/completions", {"usage": {}})

    snapshot = meter.snapshot()
    assert snapshot.embedding_calls == 1
    assert snapshot.llm_calls == 1
    assert snapshot.missing_usage_calls == 2


def test_mem0_result_helpers_preserve_event_provenance() -> None:
    payload = {
        "results": [
            {
                "memory": "用户居住在北京",
                "metadata": {
                    "mnemos_source_event_ids": ["event-1", "event-2"]
                },
            },
            "ignored",
        ]
    }

    rows = extract_rows(payload)
    assert len(rows) == 1
    assert source_event_ids(rows[0]) == ["event-1", "event-2"]


def replay_request(timestamp, user="user-a", role="user"):
    return wrapper.WriteRequest(
        event_id=f"{user}-arrived", tenant_id="tenant-a", user_id=user,
        session_id="session-a", event_type="message",
        content={"role": role, "text": "货物今天收到，昨天还未到。"},
        timestamp=timestamp,
    )


@pytest.mark.parametrize("timestamp", ["not-a-date", "2026-03-13T10:06:00"])
def test_replay_rejects_unknown_source_clock(timestamp):
    with pytest.raises(ValidationError):
        replay_request(timestamp)


@pytest.mark.asyncio
async def test_parallel_replays_deliver_each_source_clock_to_mem0_extraction(monkeypatch):
    calls = []

    def add(**kwargs):
        calls.append(kwargs)
        return {"results": []}

    monkeypatch.setattr(wrapper.app.state, "memory", SimpleNamespace(add=add), raising=False)
    monkeypatch.setattr(wrapper.app.state, "usage_meter", UsageMeter(), raising=False)
    monkeypatch.setattr(wrapper.app.state, "require_usage", True, raising=False)
    requests = [replay_request("2026-03-13T10:06:00+08:00"),
                replay_request("2025-12-31T23:30:00-05:00", "user-b", "assistant")]
    await asyncio.gather(*(wrapper.write_memory(request) for request in requests))
    by_scope = {call["user_id"]: call for call in calls}
    for request in requests:
        call = by_scope[mem0_user_scope(request.tenant_id, request.user_id)]
        stamp = request.timestamp.isoformat()
        assert stamp in call["prompt"] and "not the runtime" in call["prompt"]
        assert call["messages"][0]["role"] == request.content["role"]
        assert call["messages"][0]["content"] == (
            f"[Source message timestamp: {stamp}]\n{request.content['text']}"
        )
        assert call["metadata"]["mnemos_timestamp"] == stamp
        assert call["metadata"]["mnemos_source_event_ids"] == [request.event_id]
        assert call["infer"] is True
        assert "timestamp" not in call  # Unsupported by the pinned OSS API.
