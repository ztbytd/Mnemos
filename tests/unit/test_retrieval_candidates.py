"""Focused tests for model-supplied clues and multi-route candidate fusion."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.retrieval.intent import QueryIntent, QueryInterpretation, TemporalFocus
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.retrievers.keyword import KeywordRetriever
from mnemos.core.retrieval.retrievers.semantic import SemanticRetriever
from mnemos.core.retrieval.retrievers.temporal import TimeRange
from mnemos.core.retrieval.router import IntentRouter
from mnemos.core.retrieval.service import RecallService


def _memory(memory_id: int):
    return SimpleNamespace(id=memory_id)


def test_keyword_search_uses_model_clues_without_splitting_chinese():
    retriever = KeywordRetriever(SimpleNamespace())

    keywords = retriever._extract_keywords(
        "之前说交付到长沙的项目，负责人是谁？", ["长沙", "负责人"]
    )

    assert keywords == ["长沙", "负责人"]


def test_keyword_search_keeps_query_intact_without_model_clues():
    retriever = KeywordRetriever(SimpleNamespace())

    keywords = retriever._extract_keywords("CA1234 航班号和 alice@new.example 是什么？")

    assert keywords == ["CA1234 航班号和 alice@new.example 是什么？"]


def test_unbounded_temporal_results_only_rerank_relevant_candidates():
    semantic = [(_memory(1), 0.9)]
    keyword = [(_memory(2), 0.8)]
    temporal = [(_memory(3), 1.0), (_memory(2), 1.0), (_memory(1), 1.0)]

    filtered = RecallService._filter_temporal_results(
        semantic, keyword, temporal, time_range=None
    )

    assert [memory.id for memory, _score in filtered] == [2, 1]


def test_explicit_time_range_can_supply_temporal_candidates():
    temporal = [(_memory(3), 1.0)]

    filtered = RecallService._filter_temporal_results(
        [], [], temporal, time_range=TimeRange()
    )

    assert filtered == temporal


def test_rrf_ignores_zero_weight_sources():
    relevant = _memory(1)
    disabled = _memory(2)

    results = MemoryReranker().rerank_rrf(
        {"semantic": [(relevant, 0.9)], "temporal": [(disabled, 1.0)]},
        weights={"semantic": 1.0, "temporal": 0.0},
    )

    assert [memory.id for memory, _score in results] == [1]


def test_current_focus_keeps_only_relevant_temporal_bridge_evidence() -> None:
    old = SimpleNamespace(id=1, fact_time_scope="past", valid_to=None)
    current = SimpleNamespace(id=2, fact_time_scope="current", valid_to=None)
    legacy = SimpleNamespace(id=3, fact_time_scope="unknown", valid_to=None)
    future = SimpleNamespace(id=4, fact_time_scope="future", valid_to=None)
    ranked = [(old, 0.9), (future, 0.85), (legacy, 0.8), (current, 0.7)]

    selected = RecallService._apply_fact_time_focus(ranked, TemporalFocus.CURRENT)

    assert [memory.id for memory, _ in selected] == [3, 2]
    bridged = RecallService._apply_fact_time_focus(
        ranked, TemporalFocus.CURRENT, bridge_ids={1, 4}
    )

    assert [memory.id for memory, _ in bridged] == [1, 4, 3, 2]
    assert RecallService._apply_fact_time_focus(ranked, TemporalFocus.UNKNOWN) == ranked


def test_current_focus_excludes_expired_fact_interval_unless_it_is_a_bridge() -> None:
    now = datetime.now(UTC)
    ended = SimpleNamespace(
        id=1, fact_time_scope="current", fact_valid_to=now - timedelta(days=1)
    )
    active = SimpleNamespace(
        id=2, fact_time_scope="current",
        fact_valid_from=now - timedelta(days=1),
        fact_valid_to=now + timedelta(days=1),
    )

    selected = RecallService._apply_fact_time_focus(
        [(ended, 0.9), (active, 0.8)], TemporalFocus.CURRENT
    )

    assert [memory.id for memory, _ in selected] == [2]
    bridged = RecallService._apply_fact_time_focus(
        [(ended, 0.9), (active, 0.8)], TemporalFocus.CURRENT,
        bridge_ids={1},
    )
    assert [memory.id for memory, _ in bridged] == [1, 2]


@pytest.mark.parametrize("clue", ["City X", "a synonym for City X", "QF-21", "QF-210", "??????"])
def test_entity_clue_does_not_narrow_or_bind_candidates_before_model_review(clue):
    ranked = [(SimpleNamespace(id=1, structured_data={"subject": "Project A", "value": "City X"}), .9),
              (SimpleNamespace(id=2, structured_data={"subject": "Project B", "value": "QF-21"}), .8)]
    pool, bridges, complete = RecallService._reference_context_candidates(
        ranked, ranked, TemporalFocus.UNKNOWN, (clue,), 10)
    assert pool == ranked and bridges == set() and complete


def test_past_focus_keeps_history_and_prioritizes_it_over_current() -> None:
    current = SimpleNamespace(id=2, fact_time_scope="current", valid_to=None)
    old_version = SimpleNamespace(id=1, fact_time_scope="current", valid_to="closed")
    past_fact = SimpleNamespace(id=3, fact_time_scope="past", valid_to=None)

    selected = RecallService._apply_fact_time_focus(
        [(current, 0.9), (old_version, 0.8), (past_fact, 0.7)],
        TemporalFocus.PAST,
    )

    assert [memory.id for memory, _ in selected] == [1, 3, 2]


@pytest.mark.asyncio
async def test_async_retrievers_do_not_overlap_on_shared_session():
    active = 0
    calls: list[str] = []

    async def run(name: str):
        nonlocal active
        active += 1
        try:
            assert active == 1
            calls.append(name)
            return []
        finally:
            active -= 1

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.enable_semantic = True
    service.enable_keyword = True
    service.enable_temporal = True
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=lambda **kwargs: run("semantic")
    )
    service.keyword_retriever = SimpleNamespace(
        retrieve_async=lambda **kwargs: run("keyword")
    )
    service.temporal_retriever = SimpleNamespace(
        retrieve_async=lambda **kwargs: run("temporal")
    )
    service.reranker = SimpleNamespace(rerank=lambda **kwargs: [])
    service.rerank_method = "rrf"
    service.evidence_assembler = SimpleNamespace(
        assemble_async=lambda results: run("evidence")
    )

    result, intent, _confidence = await service.recall_async(
        query="以前发生过什么",
        tenant_id="tenant",
        user_id="user",
        intent=QueryIntent.HISTORY,
    )

    assert result == []
    assert intent == QueryIntent.HISTORY
    assert calls == ["semantic", "keyword", "temporal", "evidence"]


@pytest.mark.asyncio
async def test_task_confidence_does_not_filter_semantic_candidates():
    old = SimpleNamespace(id=1, confidence=0.95, content="Earlier preference")
    current = SimpleNamespace(id=2, confidence=0.98, content="Current preference")
    semantic_kwargs = {}

    async def semantic_retrieve(**kwargs):
        semantic_kwargs.update(kwargs)
        return [(current, 0.62), (old, 0.58)]

    async def keyword_retrieve(**_kwargs):
        return [(old, 0.5)]

    async def temporal_retrieve(**_kwargs):
        return [(current, 1.0), (old, 1.0)]

    async def assemble(results):
        return [SimpleNamespace(memory=memory) for memory, _score in results]

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(retrieve_async=semantic_retrieve)
    service.keyword_retriever = SimpleNamespace(retrieve_async=keyword_retrieve)
    service.temporal_retriever = SimpleNamespace(retrieve_async=temporal_retrieve)
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_assembler = SimpleNamespace(
        assemble_async=assemble,
        attach_source_events_async=AsyncMock(side_effect=lambda rows, *_scope: rows),
    )

    recalled, intent, _confidence = await service.recall_async(
        query="What is the current preference?",
        tenant_id="tenant",
        user_id="user",
        intent=QueryIntent.TASK,
    )

    assert intent == QueryIntent.TASK
    assert "min_similarity" not in semantic_kwargs
    assert [item.memory.id for item in recalled] == [1, 2]


@pytest.mark.asyncio
async def test_async_recall_applies_evidence_selection_before_assembling():
    relevant = SimpleNamespace(id=1, confidence=0.95, content="Pet name")
    unrelated = SimpleNamespace(id=2, confidence=0.95, content="Curtains")

    async def semantic_retrieve(**_kwargs):
        return [(relevant, 0.6), (unrelated, 0.2)]

    async def choose(_query, _target, _focus, ranked, _bridge_ids):
        return [pair for pair in ranked if pair[0].id == relevant.id], "selected"

    async def assemble(results):
        return [SimpleNamespace(memory=memory) for memory, _score in results]

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = False
    service.semantic_retriever = SimpleNamespace(retrieve_async=semantic_retrieve)
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10, select_async=AsyncMock(side_effect=choose)
    )
    service.evidence_assembler = SimpleNamespace(assemble_async=assemble)
    trace = {}

    recalled, _intent, _confidence = await service.recall_async(
        query="What is the pet's name?", tenant_id="tenant", user_id="user",
        intent=QueryIntent.TASK, limit=1, diagnostics=trace,
    )

    assert [item.memory.id for item in recalled] == [1]
    assert trace["post_confidence_candidate_ids"] == [1, 2]
    assert trace["post_fact_time_candidate_ids"] == [1, 2]
    assert trace["pre_evidence_selection_candidate_ids"] == [1, 2]
    assert trace["post_evidence_selection_candidate_ids"] == [1]
    assert trace["selected_candidate_ids"] == [1]
    assert trace["final_candidate_ids"] == [1]
    assert trace["evidence_selector_status"] == "selected"
    assert trace["retrieval_status"] == "completed"


@pytest.mark.asyncio
async def test_intent_and_embedding_overlap_before_serial_database_retrieval():
    intent_started = asyncio.Event()
    embedding_started = asyncio.Event()
    calls = []

    async def classify(_query):
        intent_started.set()
        await embedding_started.wait()
        return QueryInterpretation(QueryIntent.HISTORY, 0.9, TemporalFocus.PAST)

    async def embed(_query):
        embedding_started.set()
        await intent_started.wait()
        return [0.1, 0.2]

    async def semantic_retrieve(**kwargs):
        assert kwargs["query_embedding"] == [0.1, 0.2]
        assert kwargs["include_inactive"] is True
        calls.append("semantic")
        return []

    async def keyword_retrieve(**_kwargs):
        calls.append("keyword")
        return []

    async def temporal_retrieve(**_kwargs):
        calls.append("temporal")
        return []

    async def assemble(_results):
        calls.append("evidence")
        return []

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_classifier = SimpleNamespace(classify_detailed_async=classify)
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        embedding_service=SimpleNamespace(generate_embedding_async=embed),
        retrieve_async=semantic_retrieve,
    )
    service.keyword_retriever = SimpleNamespace(retrieve_async=keyword_retrieve)
    service.temporal_retriever = SimpleNamespace(retrieve_async=temporal_retrieve)
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_assembler = SimpleNamespace(assemble_async=assemble)

    recalled, intent, confidence = await asyncio.wait_for(
        service.recall_async(
            query="以前的偏好是什么？", tenant_id="tenant", user_id="user"
        ),
        timeout=2,
    )

    assert recalled == []
    assert (intent, confidence) == (QueryIntent.HISTORY, 0.9)
    assert calls == ["semantic", "keyword", "temporal", "evidence"]


@pytest.mark.asyncio
async def test_embedding_failure_keeps_keyword_and_temporal_retrieval():
    async def embed(_query):
        raise RuntimeError("embedding unavailable")

    async def retrieve(**_kwargs):
        raise AssertionError("semantic database search must not run")

    calls = []

    async def fallback_retrieve(**_kwargs):
        calls.append("fallback")
        return []

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_classifier = SimpleNamespace(
        classify_detailed_async=AsyncMock(
            return_value=QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN
            )
        )
    )
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        embedding_service=SimpleNamespace(generate_embedding_async=embed),
        retrieve_async=retrieve,
    )
    service.keyword_retriever = SimpleNamespace(retrieve_async=fallback_retrieve)
    service.temporal_retriever = SimpleNamespace(retrieve_async=fallback_retrieve)
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_assembler = SimpleNamespace(assemble_async=AsyncMock(return_value=[]))

    recalled, intent, _confidence = await service.recall_async(
        query="test", tenant_id="tenant", user_id="user"
    )

    assert recalled == []
    assert intent == QueryIntent.TASK
    assert calls == ["fallback", "fallback"]


@pytest.mark.asyncio
async def test_prepared_embedding_is_not_requested_twice():
    retriever = SemanticRetriever.__new__(SemanticRetriever)
    retriever.embedding_service = SimpleNamespace(generate_embedding_async=AsyncMock())
    retriever.vector_repo = SimpleNamespace(
        search_similar_async=AsyncMock(return_value=[])
    )

    await retriever.retrieve_async(
        query="test",
        tenant_id="tenant",
        user_id="user",
        query_embedding=[0.1, 0.2],
    )

    retriever.embedding_service.generate_embedding_async.assert_not_awaited()
    assert retriever.vector_repo.search_similar_async.await_args.kwargs[
        "query_embedding"
    ] == [0.1, 0.2]


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", [QueryIntent.CHAT, QueryIntent.UNKNOWN])
async def test_chat_and_unknown_do_not_search_memory(intent):
    search = AsyncMock(side_effect=AssertionError("memory search must be skipped"))
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.intent_classifier = SimpleNamespace(
        classify_detailed_async=AsyncMock(
            return_value=QueryInterpretation(intent, 0.9, TemporalFocus.UNKNOWN)
        )
    )
    service.semantic_retriever = SimpleNamespace(
        embedding_service=SimpleNamespace(
            generate_embedding_async=AsyncMock(return_value=[0.1])
        ),
        retrieve_async=search,
    )
    service.keyword_retriever = SimpleNamespace(retrieve_async=search)
    service.temporal_retriever = SimpleNamespace(retrieve_async=search)
    trace = {}

    recalled, routed_intent, _ = await service.recall_async(
        query="ambiguous query", tenant_id="tenant", user_id="user", diagnostics=trace
    )

    assert recalled == []
    assert routed_intent == intent
    assert trace["retrieval_status"] == "skipped_by_intent"
    search.assert_not_awaited()


def test_sync_unknown_does_not_search_memory():
    search = Mock(side_effect=AssertionError("memory search must be skipped"))
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.intent_classifier = SimpleNamespace(
        classify_detailed=Mock(return_value=QueryInterpretation(
            QueryIntent.UNKNOWN, 0.0, TemporalFocus.UNKNOWN,
        ))
    )
    service.semantic_retriever = SimpleNamespace(retrieve=search)
    service.keyword_retriever = SimpleNamespace(retrieve=search)
    service.temporal_retriever = SimpleNamespace(retrieve=search)

    recalled, intent, _ = service.recall(
        query="继续。", tenant_id="tenant", user_id="user"
    )

    assert recalled == []
    assert intent == QueryIntent.UNKNOWN
    search.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("historical,expected", [(False, False), (True, True)])
async def test_past_focus_only_opens_inactive_versions_when_requested(historical, expected):
    semantic_kwargs = {}

    async def search(**kwargs):
        semantic_kwargs.update(kwargs)
        return []

    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_router = IntentRouter()
    service.intent_classifier = SimpleNamespace(
        classify_detailed_async=AsyncMock(return_value=QueryInterpretation(
            QueryIntent.TASK, 0.9, TemporalFocus.PAST,
            include_historical_evidence=historical,
        ))
    )
    service.semantic_retriever = SimpleNamespace(
        embedding_service=SimpleNamespace(
            generate_embedding_async=AsyncMock(return_value=[0.1])
        ),
        retrieve_async=search,
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_assembler = SimpleNamespace(assemble_async=AsyncMock(return_value=[]))

    await service.recall_async(query="past event", tenant_id="tenant", user_id="user")

    assert semantic_kwargs["include_inactive"] is expected


@pytest.mark.asyncio
async def test_evidence_selector_failure_withholds_unverified_candidates():
    candidate = SimpleNamespace(id=1, confidence=0.95, content="unrelated detail")
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = False
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=AsyncMock(return_value=[(candidate, 0.2)])
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10,
        select_async=AsyncMock(return_value=([(candidate, 0.2)], "failed")),
    )
    service.evidence_assembler = SimpleNamespace(assemble_async=AsyncMock(return_value=[]))
    trace = {}

    recalled, _, _ = await service.recall_async(
        query="unanswered fact", tenant_id="tenant", user_id="user",
        intent=QueryIntent.TASK, diagnostics=trace,
    )

    assert recalled == []
    assert trace["evidence_selector_status"] == "failed"
    assert trace["selected_candidate_ids"] == []
    assert trace["retrieval_status"] == "evidence_unavailable"


@pytest.mark.asyncio
async def test_empty_evidence_selection_is_distinct_from_provider_failure():
    candidate = SimpleNamespace(id=1, confidence=0.95, content="same topic, no answer")
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = False
    service.semantic_retriever = SimpleNamespace(
        retrieve_async=AsyncMock(return_value=[(candidate, 0.6)])
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=10, select_async=AsyncMock(return_value=([], "selected"))
    )
    service.evidence_assembler = SimpleNamespace(assemble_async=AsyncMock(return_value=[]))
    trace = {}

    recalled, _, _ = await service.recall_async(
        query="missing answer", tenant_id="tenant", user_id="user",
        intent=QueryIntent.TASK, diagnostics=trace,
    )

    assert recalled == []
    assert trace["evidence_selector_status"] == "selected_empty"
    assert trace["retrieval_status"] == "no_evidence"
