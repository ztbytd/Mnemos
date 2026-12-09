"""Step 8: evidence provenance and budget must preserve a complete bundle."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.evidence import EvidenceAssembler, SourceEvent
from mnemos.core.retrieval.intent import QueryIntent
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.router import IntentRouter
from mnemos.core.retrieval.service import RecallService


def _item(content: str, source_events=None, source_ids=None):
    return SimpleNamespace(
        memory=SimpleNamespace(memory_type="fact", content=content, valid_to=None),
        source_ref=SimpleNamespace(event_ids=source_ids or []),
        source_events=source_events or [],
    )


def test_assembly_copies_provenance_confidence_and_validity():
    now = datetime(2026, 4, 1, tzinfo=UTC)
    source = uuid4()
    memory = SimpleNamespace(
        content="负责人是陆晴", source_event_ids=[source], created_at=now,
        valid_from=now, valid_to=None, confidence=0.85,
    )

    result = EvidenceAssembler(None).assemble([(memory, 0.73)])[0]

    assert result.source_ref.event_ids == [str(source)]
    assert result.source_ref.created_at == now
    assert result.valid_period.valid_from == now
    assert result.valid_period.valid_to is None
    assert result.confidence == 0.85
    assert result.score == 0.73


def test_budget_must_not_return_only_one_half_of_selected_evidence():
    service = RecallService.__new__(RecallService)
    items = [_item("甲" * 20), _item("乙" * 20)]

    assert service._apply_token_budget(items, 40) == []


def test_review_budget_counts_original_excerpt():
    service = RecallService.__new__(RecallService)
    source = SourceEvent(
        str(uuid4()), "message", {"role": "user", "text": "原" * 1000},
        datetime(2026, 4, 1, tzinfo=UTC),
    )
    item = _item("短摘要", [source], [source.event_id])

    assert service._estimate_token_count([item]) > 100
    assert service._apply_token_budget([item], 100, include_l0=True) == []


def test_review_prompt_marks_unavailable_l0_sources():
    available, missing = str(uuid4()), str(uuid4())
    source = SourceEvent(
        available, "message", {"role": "user", "text": "原话"},
        datetime(2026, 4, 1, tzinfo=UTC),
    )
    item = _item("摘要", [source], [available, missing])
    service = ChatService.__new__(ChatService)

    prompt, _preview = service._build_system_prompt([item], intent=QueryIntent.REVIEW)

    assert available in prompt
    assert missing in prompt
    assert "未读取到" in prompt


@pytest.mark.asyncio
async def test_detailed_drilldown_scopes_and_orders_original_events():
    first_id, second_id, foreign_id = uuid4(), uuid4(), uuid4()
    now = datetime(2026, 4, 1, tzinfo=UTC)

    def event(event_id, user="user-1"):
        return SimpleNamespace(
            id=1, event_id=event_id, tenant_id="tenant-1", user_id=user,
            agent_id="agent-1", session_id="session-1", event_type="message",
            content={"role": "user", "text": str(event_id)},
            created_at=now, event_metadata=None,
        )

    rows = [event(second_id), event(foreign_id, "other"), event(first_id)]
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        scalars=lambda: SimpleNamespace(all=lambda: rows)
    )))

    details = await EvidenceAssembler(session).get_source_events_with_context_async(
        [first_id, second_id, foreign_id], context_window=0,
        tenant_id="tenant-1", user_id="user-1", agent_id="agent-1",
    )

    assert [detail.event_id for detail in details] == [str(first_id), str(second_id)]
    assert session.execute.await_count == 1
    params = session.execute.await_args.args[0].compile().params
    assert {"tenant_id_1", "user_id_1", "agent_id_1"} <= set(params)


@pytest.mark.asyncio
async def test_detailed_drilldown_context_uses_same_session_only():
    event_id = uuid4()
    now = datetime(2026, 4, 1, tzinfo=UTC)
    event = SimpleNamespace(
        id=1, event_id=event_id, tenant_id="tenant-1", user_id="user-1",
        agent_id="agent-1", session_id="session-1", event_type="message",
        content={"role": "user", "text": "原话"}, created_at=now,
        event_metadata=None,
    )

    def result(rows):
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))

    session = SimpleNamespace(execute=AsyncMock(side_effect=[
        result([event]), result([]), result([]),
    ]))

    details = await EvidenceAssembler(session).get_source_events_with_context_async(
        [event_id], context_window=2,
        tenant_id="tenant-1", user_id="user-1", agent_id="agent-1",
    )

    assert details[0].context is None
    assert session.execute.await_count == 3
    for call in session.execute.await_args_list[1:]:
        params = call.args[0].compile().params
        assert "session-1" in params.values()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit,budget,expected_status",
    [(1, 4000, "evidence_over_limit"), (2, 30, "evidence_over_budget")],
)
async def test_recall_never_returns_partial_verified_bundle(
    limit, budget, expected_status,
):
    candidates = [
        SimpleNamespace(id=1, confidence=0.95, content="甲" * 20),
        SimpleNamespace(id=2, confidence=0.95, content="乙" * 20),
    ]
    selected = [(memory, 0.8) for memory in candidates]
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=AsyncMock(return_value=selected)
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10,
        select_async=AsyncMock(return_value=(selected, "selected")),
    )
    service.evidence_assembler = SimpleNamespace(
        assemble_async=AsyncMock(side_effect=lambda rows: [
            _item(memory.content) for memory, _score in rows
        ]),
        attach_source_events_async=AsyncMock(side_effect=lambda rows, *_scope: rows),
    )
    diagnostics = {}

    recalled, _intent, _confidence = await service.recall_async(
        "查询两段证据", "tenant-1", "user-1", "agent-1",
        intent=QueryIntent.TASK, limit=limit, token_budget=budget,
        diagnostics=diagnostics,
    )

    assert recalled == []
    assert diagnostics["retrieval_status"] == expected_status
