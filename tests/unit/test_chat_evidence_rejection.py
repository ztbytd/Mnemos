"""A rejected evidence bundle must not become an ungrounded chat answer."""

import time
from unittest.mock import AsyncMock

import pytest

from mnemos.core.chat.service import (
    ChatService, ChatStreamContext, rejected_evidence_reply,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["evidence_over_budget", "evidence_over_limit"])
async def test_regular_chat_skips_model_for_rejected_bundle(status):
    service = ChatService.__new__(ChatService)
    diagnostic = {"status": status, "selected_count": 6, "delivered_count": 0}
    service._recall_and_build_prompt = AsyncMock(return_value=(
        [], 1.0, "base prompt", "", diagnostic,
    ))
    service._generate_reply = AsyncMock()
    service._repair_missing_citations = AsyncMock()

    result = await service.chat_async(
        tenant_id="tenant", user_id="user", message="我的项目负责人是谁？",
        write_back=False,
    )

    assert result["reply"] == rejected_evidence_reply(diagnostic)
    assert result["retrieval_diagnostic"] == diagnostic
    assert result["used_memory"] is False
    assert result["token_usage"] is None
    assert result["answer_citations"] == []
    assert result["citation_repair_diagnostic"]["status"] == "skipped_evidence_rejected"
    service._generate_reply.assert_not_awaited()
    service._repair_missing_citations.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["evidence_over_budget", "evidence_over_limit"])
async def test_stream_chat_returns_same_rejection_without_model(status):
    service = ChatService.__new__(ChatService)
    service.has_api_key = False
    service._repair_missing_citations = AsyncMock()
    context = ChatStreamContext(
        tenant_id="tenant", user_id="user", agent_id="agent",
        message="我的项目负责人是谁？", session_id=None, history=None,
        started_at=time.time(), system_prompt="base prompt", recalled=[],
        injected_preview="", recall_ms=1.0, write_event_id=None,
        extraction_queued=False, memory_status=None,
        retrieval_diagnostic={"status": status, "selected_count": 6,
                              "delivered_count": 0},
    )

    updates = [update async for update in service.generate_reply_stream(context)]
    assert [update["type"] for update in updates] == ["delta", "complete"]
    assert updates[0]["text"] == rejected_evidence_reply(context.retrieval_diagnostic)
    assert updates[1]["token_usage"] is None

    result = await service.complete_stream_async(
        context, reply=updates[1]["reply"], token_usage=None, llm_ms=0.0,
    )
    assert result["reply"] == updates[0]["text"]
    assert result["retrieval_diagnostic"] == context.retrieval_diagnostic
    assert result["citation_repair_diagnostic"]["status"] == "skipped_evidence_rejected"
    service._repair_missing_citations.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["no_evidence", "recall_failed"])
async def test_unrelated_empty_states_do_not_claim_bundle_rejection(status):
    service = ChatService.__new__(ChatService)
    diagnostic = {"status": status, "selected_count": 0, "delivered_count": 0}
    service._recall_and_build_prompt = AsyncMock(return_value=(
        [], 1.0, "base prompt", "", diagnostic,
    ))
    service._generate_reply = AsyncMock(return_value=("正常对话回复", None))
    service._repair_missing_citations = AsyncMock(return_value=("正常对话回复", None, False))
    service.citation_repair_diagnostic = {"status": "disabled_or_no_evidence"}

    result = await service.chat_async(
        tenant_id="tenant", user_id="user", message="你好",
        write_back=False,
    )

    assert result["reply"] == "正常对话回复"
    assert result["retrieval_diagnostic"]["status"] == status
    service._generate_reply.assert_awaited_once()
