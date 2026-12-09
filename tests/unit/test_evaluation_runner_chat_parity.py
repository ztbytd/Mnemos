"""The full offline mode must use the same recall and prompt contract as chat."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from evaluation import runner as runner_module
from evaluation.datasets.base import Query, ScenarioType, WriteEvent
from mnemos.core.chat.service import DEFAULT_CHAT_RECALL_LIMIT, ChatService
from mnemos.core.retrieval.intent import QueryIntent


@pytest.mark.asyncio
async def test_history_concat_delivers_source_dates_and_roles_to_answer_model(monkeypatch):
    from mnemos.core.chat.service import SOURCE_RELATIVE_TIME_RULES

    calls = []

    async def generate(self, prompt, question, history):
        calls.append((prompt, ChatService._build_messages(prompt, question, history)))
        return "已收到。", None

    monkeypatch.setattr(ChatService, "_generate_reply", generate)
    runner = runner_module.EvaluationRunner(
        SimpleNamespace(session=object()), SimpleNamespace(), mode="history_concat",
    )
    at = datetime.fromisoformat("2026-03-13T10:06:00+08:00")
    events = [
        WriteEvent("e1", "t", "u", "s", "message", {"role": "user", "text": "货物今天收到了。"}, None, at),
        WriteEvent("e2", "t", "u", "s", "message", {"role": "assistant", "text": "好的。"}, None, at),
        WriteEvent("e3", "other-tenant", "u", "s", "message", {"role": "user", "text": "别人的记录"}, None, at),
    ]
    runner._build_event_history(events)
    query = Query("q", "t", "u", "货物到货了吗？", [], ScenarioType.UPDATE, None,
                  as_of=datetime.fromisoformat("2026-03-15T09:00:00+08:00"))
    result = (await runner._run_recall_phase([query], verbose=False))[0]
    assert result.is_success, result.error
    prompt, messages = calls[0]
    assert SOURCE_RELATIVE_TIME_RULES in prompt
    assert query.as_of.isoformat() in prompt
    assert messages[1] == {"role": "user", "content": f"[原始消息时间：{at.isoformat()}]\n货物今天收到了。"}
    assert messages[2]["role"] == "assistant" and at.isoformat() in messages[2]["content"]
    assert all("别人的记录" not in message["content"] for message in messages)
    assert events[0].content["text"] == "货物今天收到了。"


@pytest.mark.asyncio
async def test_full_mode_uses_chat_recall_defaults_and_history_prompt(
    monkeypatch,
) -> None:
    recalled = [
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="fact",
                content="旧版本事实",
                confidence=0.9,
                valid_to=datetime(2026, 9, 22, tzinfo=UTC),
            ),
            source_ref=SimpleNamespace(event_ids=[]),
        ),
        SimpleNamespace(
            memory=SimpleNamespace(
                memory_type="fact",
                content="当前版本事实",
                confidence=0.9,
                valid_to=None,
            ),
            source_ref=SimpleNamespace(event_ids=[]),
        ),
    ]
    calls = []
    prompts = []

    class FakeRecallService:
        async def recall_async(self, **kwargs):
            calls.append(kwargs)
            return recalled, QueryIntent.HISTORY, 0.9

    class FakeChatService:
        _build_system_prompt = ChatService._build_system_prompt
        _visible_l0_sources = staticmethod(ChatService._visible_l0_sources)

        def __init__(self, session):
            pass

        async def _generate_reply(self, system_prompt, message, history):
            prompts.append(system_prompt)
            return "完整回答", None

    monkeypatch.setattr(runner_module, "ChatService", FakeChatService)
    runner = runner_module.EvaluationRunner(
        SimpleNamespace(session=object()),
        FakeRecallService(),
        mode="full",
    )
    query = Query(
        query_id="history-query",
        tenant_id="tenant-a",
        user_id="user-a",
        query_text="之前的情况有什么变化？",
        expected_memory_keywords=[],
        scenario=ScenarioType.TEMPORAL,
        metadata=None,
    )

    result = (await runner._run_recall_phase([query], verbose=False))[0]

    assert result.is_success, result.error
    assert result.recalled_validity == ["historical", "current"]
    assert result.retrieval_intent == "history"
    assert len(calls) == 1
    trace = calls[0].pop("diagnostics")
    assert trace["answer_evidence_budget"]["delivered_tokens"] > 0
    assert calls == [
        {
            "query": query.query_text,
            "tenant_id": query.tenant_id,
            "user_id": query.user_id,
            "agent_id": "frontend-chat",
            "limit": DEFAULT_CHAT_RECALL_LIMIT,
            "min_confidence": None,
            "token_budget": runner_module.chat_evidence_budget(query.query_text, None),
            "as_of": None,
            "complete_selected_evidence": True,
        }
    ]
    assert "区分旧状态与最后已知的新状态" in prompts[0]
    assert "[fact; 记录已失效" in prompts[0]
    assert "[fact; 记录未撤销; 未提供明确时间]" in prompts[0]
    assert "旧版本事实" in prompts[0]
    assert "当前版本事实" in prompts[0]
