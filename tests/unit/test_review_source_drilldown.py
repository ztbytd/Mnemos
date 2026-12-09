"""Review checks scoped L0 events and exposes selected original sources."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mnemos.api.routes.chat import RecalledMemory
from mnemos.api.routes import recall as recall_routes
from mnemos.api.models import RecallRequest
from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.evidence import EvidenceAssembler, SourceEvent, SourceSpan
from mnemos.core.retrieval.evidence import source_preview_enabled
from mnemos.core.retrieval.intent import QueryIntent
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.router import IntentRouter
from mnemos.core.retrieval.service import RecallService


def test_history_uses_l0_for_all_selected_multiple_versions():
    now = datetime(2026, 4, 1, tzinfo=UTC)
    items = []
    for memory_id, content, original in (
        (2, "项目负责人是姜宛。", "这个项目的负责人是姜宛。"),
        (11, "项目负责人现在是陆晴。", "项目原来由姜宛负责，现在改由陆晴负责。"),
    ):
        event = SourceEvent(str(uuid4()), "message", {"role": "user", "text": original}, now)
        items.append(SimpleNamespace(
            memory=SimpleNamespace(
                id=memory_id, memory_type="fact", content=content,
                valid_to=None, fact_time_scope="unknown", assertion_status=None,
            ),
            source_ref=SimpleNamespace(event_ids=[event.event_id]),
            source_events=[event], evidence_role="answer", support_status="selected",
        ))

    service = ChatService.__new__(ChatService)
    prompt, _ = service._build_system_prompt(items, intent=QueryIntent.HISTORY)
    single_prompt, _ = service._build_system_prompt(items[:1], intent=QueryIntent.HISTORY)

    assert "项目原来由姜宛负责，现在改由陆晴负责。" in prompt
    assert "L0 原始事件" in prompt
    assert "L0 原始事件" not in single_prompt
    assert source_preview_enabled("history", len(items))


@pytest.mark.asyncio
async def test_review_selector_reads_scoped_candidate_l0_before_selection():
    event_id = uuid4()
    event = SimpleNamespace(
        event_id=event_id, event_type="message",
        content={"role": "user", "text": "原来由姜宛统筹，现在改由陆晴统筹。"},
    )
    result = SimpleNamespace(
        scalars=lambda: SimpleNamespace(all=lambda: [event])
    )
    service = RecallService.__new__(RecallService)
    service.session = SimpleNamespace(execute=AsyncMock(return_value=result))
    candidate = SimpleNamespace(id=11, source_event_ids=[event_id])

    payload = await service._review_selector_sources_async(
        [(candidate, 0.8)], "tenant-1", "user-1", "agent-1",
    )

    assert payload[11][0]["content"] == event.content
    stmt = service.session.execute.await_args.args[0]
    assert {"tenant_id_1", "user_id_1", "agent_id_1"} <= set(
        stmt.compile().params
    )


@pytest.mark.asyncio
async def test_source_drilldown_keeps_order_and_scope():
    first_id, second_id, alien_id = uuid4(), uuid4(), uuid4()
    now = datetime(2026, 9, 25, tzinfo=UTC)

    def event(event_id, user="user-1", agent="agent-1"):
        return SimpleNamespace(
            event_id=event_id, tenant_id="tenant-1", user_id=user,
            agent_id=agent, event_type="message",
            content={"role": "user", "text": str(event_id)}, created_at=now,
        )

    # The second source is outside the requested agent. Even a faulty session
    # result must not make it into user-visible evidence.
    rows = [event(alien_id), event(second_id, agent="other"), event(first_id)]
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    assembler = EvidenceAssembler(session)
    item = SimpleNamespace(
        memory=SimpleNamespace(source_event_ids=[second_id, first_id, alien_id]),
        source_events=[],
    )

    await assembler.attach_source_events_async(
        [item], "tenant-1", "user-1", "agent-1",
    )

    assert [source.event_id for source in item.source_events] == [
        str(first_id), str(alien_id),
    ]
    statement = session.execute.await_args.args[0]
    compiled = statement.compile(compile_kwargs={"literal_binds": True})
    sql = str(compiled)
    assert "tenant-1" in sql and "user-1" in sql and "agent-1" in sql
    assert second_id.hex in sql and first_id.hex in sql


def test_review_prompt_and_response_distinguish_original_from_memory():
    event_id = uuid4()
    now = datetime(2026, 9, 25, tzinfo=UTC)
    original = SourceEvent(
        str(event_id), "message", {"role": "user", "text": "我养的仓鼠叫芝麻。"}, now,
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(
            id=1, memory_id=uuid4(), memory_type="fact",
            content="用户养了一只叫芝麻的仓鼠。", confidence=0.9,
            agent_id="agent-1", valid_to=None,
        ),
        score=0.8,
        source_ref=SimpleNamespace(event_ids=[str(event_id)]),
        source_events=[original],
        source_spans=[SourceSpan(
            str(event_id), "text", 0, len("我养的仓鼠叫芝麻。"),
            "我养的仓鼠叫芝麻。", "source_link",
        )],
        evidence_role="answer",
    )
    service = ChatService.__new__(ChatService)

    review_prompt, review_preview = service._build_system_prompt(
        [item], intent=QueryIntent.REVIEW,
    )
    task_prompt, _ = service._build_system_prompt(
        [item], intent=QueryIntent.TASK,
    )
    serialized = service._serialize_recalled(item)
    response = RecalledMemory.model_validate(serialized)

    assert "用户养了一只叫芝麻的仓鼠" in review_preview
    assert "L0 原始事件" in review_preview
    assert str(event_id) in review_preview
    assert "我养的仓鼠叫芝麻" in review_prompt
    assert "提炼后的记忆不能冒充原话" in review_prompt
    assert "L0 原始事件" not in task_prompt
    assert response.source_event_ids == [event_id]
    assert response.source_events[0].event_id == event_id
    assert response.source_events[0].content["text"] == "我养的仓鼠叫芝麻。"
    assert response.source_spans[0].quote == "我养的仓鼠叫芝麻。"
    assert response.evidence_role == "answer"


def test_partial_review_prompt_and_response_preserve_source_without_full_claim():
    event_id = uuid4()
    now = datetime(2026, 9, 25, tzinfo=UTC)
    item = SimpleNamespace(
        memory=SimpleNamespace(
            id=1, memory_id=uuid4(), memory_type="fact",
            content="门是蓝色的。", confidence=0.9,
            agent_id="agent-1", valid_to=None,
        ),
        score=0.8,
        support_status="partial",
        source_ref=SimpleNamespace(event_ids=[str(event_id)]),
        source_events=[SourceEvent(
            str(event_id), "message", {"role": "user", "text": "门是蓝色的。"}, now,
        )],
    )
    service = ChatService.__new__(ChatService)

    prompt, preview = service._build_system_prompt([item], intent=QueryIntent.REVIEW)
    response = RecalledMemory.model_validate(service._serialize_recalled(item))

    assert "部分支持" in preview
    assert "门是蓝色的" in prompt
    assert "不得把它当成完整主张的证据" in prompt
    assert str(event_id) in prompt
    assert response.support_status == "partial"
    assert response.source_events[0].event_id == event_id


def test_contradicting_review_prompt_labels_source_as_contrary():
    event_id = uuid4()
    now = datetime(2026, 9, 25, tzinfo=UTC)
    item = SimpleNamespace(
        memory=SimpleNamespace(
            id=1, memory_id=uuid4(), memory_type="fact",
            content="不是我刷的门，是邻居刷的。", confidence=0.9,
            agent_id="agent-1", valid_to=None,
        ),
        score=0.8,
        support_status="contradicted",
        source_ref=SimpleNamespace(event_ids=[str(event_id)]),
        source_events=[SourceEvent(
            str(event_id), "message",
            {"role": "user", "text": "不是我刷的门，是邻居刷的。"}, now,
        )],
    )
    service = ChatService.__new__(ChatService)

    prompt, preview = service._build_system_prompt([item], intent=QueryIntent.REVIEW)
    response = RecalledMemory.model_validate(service._serialize_recalled(item))

    assert "相反证据" in preview
    assert "不得从另一人的行为推断" in prompt
    assert response.support_status == "contradicted"
    assert response.source_events[0].event_id == event_id


def test_long_original_is_complete_when_context_has_no_budget():
    original_text = "长" * 3000
    event_id = uuid4()
    source = SourceEvent(
        str(event_id), "message", {"role": "user", "text": original_text},
        datetime(2026, 9, 25, tzinfo=UTC),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(memory_type="fact", content="摘要", valid_to=None),
        source_events=[source],
    )
    service = ChatService.__new__(ChatService)

    prompt, preview = service._build_system_prompt(
        [item], intent=QueryIntent.REVIEW,
    )

    assert "L0 原始事件节选" not in preview
    assert original_text in preview
    assert preview in prompt
    assert source.content["text"] == original_text


@pytest.mark.asyncio
async def test_review_route_reads_sources_only_for_final_selected_memory():
    candidate = SimpleNamespace(id=1, confidence=0.95, content="记忆摘要")
    item = SimpleNamespace(memory=candidate, source_events=[])
    attach = AsyncMock(return_value=[item])
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=AsyncMock(return_value=[(candidate, 0.8)])
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10,
        select_async=AsyncMock(return_value=([(candidate, 0.8)], "selected")),
    )
    service.evidence_assembler = SimpleNamespace(
        assemble_async=AsyncMock(return_value=[item]),
        attach_source_events_async=attach,
    )

    recalled, intent, _ = await service.recall_async(
        "核查来源", "tenant-1", "user-1", "agent-1",
        intent=QueryIntent.REVIEW,
    )

    assert intent == QueryIntent.REVIEW
    assert recalled == [item]
    attach.assert_awaited_once_with(
        [item], "tenant-1", "user-1", "agent-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("selection_status,roles,expected_statuses", [
    ("partial", ["partial"], ["partial"]),
    ("contradicted", ["contradiction"], ["contradicted"]),
    ("selected", ["answer", "partial", "contradiction"], ["selected", "partial", "contradicted"]),
])
async def test_nonfull_review_evidence_reaches_l0_and_diagnostics(
    selection_status, roles, expected_statuses,
):
    candidates = [SimpleNamespace(id=index, confidence=0.95, content=f"Evidence {role}")
                  for index, role in enumerate(roles, 1)]
    items = [SimpleNamespace(memory=candidate, source_events=[]) for candidate in candidates]
    ranked = [(candidate, 0.8) for candidate in candidates]
    attach = AsyncMock(return_value=items)
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=AsyncMock(return_value=ranked)
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10,
        select_async=AsyncMock(return_value=(ranked, selection_status)),
        last_selection_roles=dict(enumerate(roles, 1)),
    )
    service.evidence_assembler = SimpleNamespace(
        assemble_async=AsyncMock(return_value=items),
        attach_source_events_async=attach,
    )
    diagnostics = {}

    recalled, intent, _ = await service.recall_async(
        "Did I paint the gate blue?", "tenant-1", "user-1", "agent-1",
        intent=QueryIntent.REVIEW, diagnostics=diagnostics,
    )

    assert intent == QueryIntent.REVIEW
    assert recalled == items
    assert [item.support_status for item in recalled] == expected_statuses
    assert diagnostics["evidence_selector_status"] == selection_status
    assert diagnostics["partial_candidate_ids"] == [index for index, role in enumerate(roles, 1) if role == "partial"]
    assert diagnostics["contradicting_candidate_ids"] == [index for index, role in enumerate(roles, 1) if role == "contradiction"]
    attach.assert_awaited_once_with(items, "tenant-1", "user-1", "agent-1")


@pytest.mark.asyncio
async def test_recall_api_exposes_original_event_and_keeps_source_reference(monkeypatch):
    event_id, memory_id = uuid4(), uuid4()
    now = datetime(2026, 9, 25, tzinfo=UTC)
    memory = SimpleNamespace(
        memory_id=memory_id, agent_id="agent-1", content="提炼的记忆",
        memory_type="fact", confidence=0.9,
        source_event_ids=[event_id], created_at=now,
        valid_from=now, valid_to=None, fact_time_scope="current",
        fact_valid_from=None, fact_valid_to=None,
    )
    source = SourceEvent(
        str(event_id), "message", {"role": "user", "text": "用户原话。"}, now,
    )
    item = SimpleNamespace(memory=memory, source_events=[source], score=0.8)
    fake_service = SimpleNamespace(
        recall_async=AsyncMock(return_value=([item], QueryIntent.REVIEW, 0.9)),
        _estimate_token_count=lambda _items: 10,
        enable_intent_routing=True,
        intent_router=SimpleNamespace(route=lambda _intent: SimpleNamespace(
            get_description=lambda: "review+l0_drill"
        )),
    )
    monkeypatch.setattr(recall_routes, "RecallService", lambda _session: fake_service)
    monkeypatch.setattr(recall_routes, "assert_tenant_access", lambda *_args: None)
    monkeypatch.setattr(recall_routes, "get_cached_recall", AsyncMock(return_value=None))
    cache_write = AsyncMock()
    monkeypatch.setattr(recall_routes, "set_cached_recall", cache_write)

    response = await recall_routes.recall_memories(
        RecallRequest(
            tenant_id="tenant-1", user_id="user-1", agent_id="agent-1",
            query="给我看原文",
        ),
        SimpleNamespace(), None,
    )

    assert response.memories[0].source_ref.event_ids == [event_id]
    assert response.memories[0].source_events[0].event_id == event_id
    assert response.memories[0].source_events[0].content["text"] == "用户原话。"
    assert cache_write.await_args.args[3]["memories"][0]["source_events"][0]["event_id"] == str(event_id)
