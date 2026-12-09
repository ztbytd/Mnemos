"""Offline regressions for the reviewed failures, with no provider or database calls."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from evaluation import runner as runner_module
from evaluation.datasets.base import Query, ScenarioType
from mnemos.config.settings import settings
from mnemos.core.chat.service import ANSWER_AVAILABILITY_RULES, ChatService, rejected_evidence_reply
from mnemos.core.ingestion.conflict import ConflictDetector
from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    MemoryWithEvidence,
    SourceEvent,
    SourceReference,
    ValidPeriod,
)
from mnemos.core.retrieval.intent import (
    IntentClassifier,
    MemoryNeed,
    QueryIntent,
    QueryInterpretation,
    TemporalFocus,
)
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.router import IntentRouter
from mnemos.core.retrieval.service import RecallService
from mnemos.storage.models import RawEvent, StructuredMemory
from tests.semantic_fixtures import reviewed_storage_inputs  # noqa: F401

NOW = datetime(2026, 6, 3, tzinfo=UTC)


def _response(data):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))],
        usage=None,
    )


def _memory(memory_id, content, sources=()):
    return StructuredMemory(
        id=memory_id,
        tenant_id="tenant",
        user_id="user",
        agent_id="agent",
        memory_type="fact",
        content=content,
        confidence=0.95,
        recall_weight=1.0,
        source_event_ids=list(sources),
        valid_from=NOW,
        valid_to=None,
    )


def _item(memory, sources=()):
    return MemoryWithEvidence(
        memory,
        0.8,
        SourceReference([str(x) for x in memory.source_event_ids], NOW),
        memory.confidence,
        ValidPeriod(NOW, None),
        source_events=list(sources),
        evidence_role="answer",
    )


@pytest.mark.parametrize("need,retrieves", [("none", True), ("personal", True), ("probe", True)])
def test_chat_intent_does_not_override_independent_memory_need(need, retrieves):
    interpretation = IntentClassifier._parse_detailed(
        _response(
            {
                "intent": "chat",
                "confidence": 0.9,
                "memory_need": need,
                "answer_target": "存放位置",
                "lookup_clues": ["纸质车票"],
            }
        )
    )
    assert (
        IntentRouter()
        .route(
            interpretation.intent,
            memory_need=interpretation.memory_need,
        )
        .retrieve_memory
        is retrieves
    )
    assert not IntentRouter().route(QueryIntent.CHAT).retrieve_memory


@pytest.mark.parametrize(
    "data,expected",
    [
        ({"answer_target": "先看什么", "lookup_clues": ["数据库复习"]}, MemoryNeed.PROBE),
        ({"memory_need": "probe"}, None),
        ({"memory_need": "invalid"}, None),
    ],
)
def test_probe_requires_an_identifiable_fact_target(data, expected):
    if expected is None:
        with pytest.raises(ValueError):
            IntentClassifier._parse_detailed(_response({"intent": "chat", "confidence": 0.8, **data}))
        return
    result = IntentClassifier._parse_detailed(
        _response({"intent": "chat", "confidence": 0.8, **data})
    )
    assert result.memory_need == expected


def _recall_service(candidates, interpretation):
    service = RecallService.__new__(RecallService)
    service.enable_intent_routing = True
    service.intent_classifier = SimpleNamespace(
        classify_detailed_async=AsyncMock(return_value=interpretation)
    )
    service.intent_router = IntentRouter()
    service.semantic_retriever = SimpleNamespace(
        embedding_service=SimpleNamespace(generate_embedding_async=AsyncMock(return_value=[0.1])),
        retrieve_async=AsyncMock(return_value=[(m, 0.8) for m in candidates]),
    )
    service.keyword_retriever = None
    service.temporal_retriever = None
    service.reranker = MemoryReranker()
    service.rerank_method = "rrf"
    service.evidence_selector = SimpleNamespace(
        max_candidates=4,
        last_selection_roles={},
        last_requirement_coverage=[],
        select_async=AsyncMock(return_value=([(m, 0.8) for m in candidates], "selected")),
    )
    service.evidence_assembler = SimpleNamespace(
        assemble_async=AsyncMock(side_effect=lambda rows: [_item(m) for m, _ in rows]),
        attach_source_events_async=AsyncMock(side_effect=lambda rows, *_args, **_kwargs: rows),
    )
    return service


@pytest.mark.asyncio
async def test_elliptical_fact_question_probes_with_bounded_candidates():
    memory = _memory(1, "纸质车票放在背包内侧小袋。")
    interpretation = QueryInterpretation(
        QueryIntent.CHAT,
        0.9,
        TemporalFocus.UNKNOWN,
        ("纸质车票",),
        "存放位置",
        memory_need=MemoryNeed.PROBE,
    )
    service = _recall_service([memory], interpretation)
    trace = {}
    recalled, intent, _ = await service.recall_async(
        "纸质车票通常放在哪里？",
        "tenant",
        "user",
        "agent",
        diagnostics=trace,
    )
    assert intent == QueryIntent.CHAT
    assert [x.memory.id for x in recalled] == [1]
    assert service.semantic_retriever.retrieve_async.await_args.kwargs["limit"] == min(
        4, settings.max_recall_results
    )
    assert trace["memory_need"] == "probe"
    assert trace["retrieval_status"] == "completed"


@pytest.mark.asyncio
async def test_explicit_general_question_still_skips_private_memory():
    service = _recall_service([], QueryInterpretation(QueryIntent.CHAT, 0.9, TemporalFocus.UNKNOWN))
    trace = {}
    recalled, _, _ = await service.recall_async(
        "一般怎样保管纸质车票？",
        "tenant",
        "user",
        "agent",
        diagnostics=trace,
    )
    assert recalled == [] and trace["retrieval_status"] == "skipped_by_intent"
    service.semantic_retriever.retrieve_async.assert_not_awaited()
    service.evidence_selector.select_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_task_fully_supplied_in_current_message_needs_no_private_lookup():
    interpretation = QueryInterpretation(
        QueryIntent.TASK,
        0.9,
        TemporalFocus.CURRENT,
        memory_need=MemoryNeed.NONE,
    )
    service = _recall_service([], interpretation)
    trace = {}
    await service.recall_async(
        "我睡觉怕光，请按这个条件帮我选窗帘。",
        "tenant",
        "user",
        "agent",
        diagnostics=trace,
    )
    assert trace["retrieval_status"] == "skipped_by_intent"
    service.semantic_retriever.retrieve_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_retrieval_is_not_reported_as_absent_records():
    service = _recall_service([], QueryInterpretation(QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN))
    service.semantic_retriever.retrieve_async.side_effect = RuntimeError("database unavailable")
    trace = {}
    await service.recall_async("邻居给了我几包种子？", "tenant", "user", "agent", diagnostics=trace)
    assert trace["retrieval_status"] == "recall_failed"
    assert trace["failed_retrieval_routes"] == ["semantic"]


@pytest.mark.asyncio
async def test_legacy_summary_only_baseline_does_not_enable_routing_or_source_drill():
    service = _recall_service([_memory(1, "海报已经领回。")], None)
    service.enable_intent_routing = False
    service._review_selector_sources_async = AsyncMock(
        side_effect=AssertionError("ablation leaked")
    )
    recalled, _, _ = await service.recall_async("海报现在如何？", "tenant", "user", "agent")
    assert len(recalled) == 1
    service.intent_classifier.classify_detailed_async.assert_not_awaited()
    service._review_selector_sources_async.assert_not_awaited()
    service.evidence_assembler.attach_source_events_async.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["no_candidates", "no_evidence", "recall_failed", "disabled"])
async def test_empty_live_prompt_keeps_shared_question_policy(status):
    service = ChatService.__new__(ChatService)
    service.recall_service = SimpleNamespace(
        recall_async=AsyncMock(return_value=([], QueryIntent.TASK, 0.9))
    )
    service.recall_service.recall_async.side_effect = lambda **kwargs: (
        kwargs["diagnostics"].update({"retrieval_status": status}) or ([], QueryIntent.TASK, 0.9)
    )
    _, _, prompt, _, diagnostic = await service._recall_and_build_prompt(
        tenant_id="tenant",
        user_id="user",
        agent_id="agent",
        message="邻居给了我几包种子？",
        use_memory=status != "disabled",
        recall_limit=5,
        min_confidence=None,
    )
    assert ANSWER_AVAILABILITY_RULES in prompt
    assert diagnostic["status"] == status
    if status == "recall_failed":
        assert "记忆检索未能完成" in prompt
    if status == "disabled":
        service.recall_service.recall_async.assert_not_awaited()


def _persistence(monkeypatch, existing, raw_events):
    service = MemoryPersistenceService.__new__(MemoryPersistenceService)
    by_id = {m.id: m for m in existing}
    repo = Mock()
    repo.get_by_id.side_effect = by_id.get
    repo.get_by_id_async = AsyncMock(side_effect=by_id.get)
    repo.get_valid_by_type.return_value = existing
    repo.get_valid_by_type_async = AsyncMock(return_value=existing)
    repo.update_async = AsyncMock()
    created = []

    def create(**kwargs):
        memory = StructuredMemory(
            id=100 + len(created), valid_from=NOW, recall_weight=1.0, **kwargs
        )
        created.append(memory)
        return memory

    repo.create.side_effect = create
    repo.create_async = AsyncMock(side_effect=create)
    service.session = object()
    service.memory_repo = repo
    service.vector_repo = Mock()
    service.vector_repo.get_by_memory_ids.return_value = {}
    service.vector_repo.get_by_memory_ids_async = AsyncMock(return_value={})
    service.vector_repo.batch_create_async = AsyncMock(return_value=[])
    service.embedding_service = Mock()
    service.embedding_service.generate_embeddings_batch.side_effect = lambda texts: [
        [0.1] for _ in texts
    ]
    service.embedding_service.generate_embeddings_batch_async = AsyncMock(
        side_effect=lambda texts: [[0.1] for _ in texts]
    )
    service.conflict_detector = ConflictDetector(
        object(), embedding_service=service.embedding_service
    )
    service.conflict_detector.memory_repo = repo
    raw_repo = SimpleNamespace(
        get_by_event_ids=Mock(return_value=raw_events),
        get_by_event_ids_async=AsyncMock(return_value=raw_events),
    )
    monkeypatch.setattr(
        "mnemos.core.ingestion.persistence.RawEventRepository", lambda _session: raw_repo
    )
    return service, created


def _event(event_id, when=NOW, **kwargs):
    return RawEvent(
        event_id=event_id,
        tenant_id="tenant",
        user_id="user",
        agent_id="agent",
        event_type="message",
        content={"role": "user", "text": "source"},
        created_at=when,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_composed_fact_keeps_only_actual_bridge_sources(monkeypatch, asynchronous):
    first, second, unrelated = uuid4(), uuid4(), uuid4()
    bridge = _memory(1, "海岸咖啡菜单的代号是潮汐。", [first])
    other = _memory(2, "另一个项目", [unrelated])
    service, created = _persistence(
        monkeypatch, [bridge, other], [_event(first, NOW - timedelta(days=1)), _event(second)]
    )
    item = ExtractedMemory(
        memory_type="fact", content="海岸咖啡菜单潮汐的字体是思源黑体。", context_memory_ids=[1]
    )
    kwargs = {
        "source_event_id": second,
        "tenant_id": "tenant",
        "user_id": "user",
        "agent_id": "agent",
        "current_memories": [bridge, other],
    }
    if asynchronous:
        await service.store_async([item], **kwargs)
    else:
        service.store([item], **kwargs)
    assert created[0].source_event_ids == [second, first]
    assert unrelated not in created[0].source_event_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "fault", ["foreign_scope", "future", "missing", "outside_context", "expired"]
)
async def test_invalid_lineage_rejected_before_embedding_and_writes(
    monkeypatch, asynchronous, fault
):
    first, second = uuid4(), uuid4()
    bridge = _memory(1, "project alias", [first])
    source = _event(first, NOW - timedelta(days=1))
    if fault == "foreign_scope":
        source.agent_id = "another-agent"
    elif fault == "future":
        source.created_at = NOW + timedelta(days=1)
    elif fault == "expired":
        bridge.valid_to = NOW
    events = [_event(second)] + ([] if fault == "missing" else [source])
    service, created = _persistence(monkeypatch, [bridge], events)
    item = ExtractedMemory(memory_type="fact", content="composed fact", context_memory_ids=[1])
    kwargs = {
        "source_event_id": second,
        "tenant_id": "tenant",
        "user_id": "user",
        "agent_id": "agent",
        "current_memories": [] if fault == "outside_context" else [bridge],
    }
    with pytest.raises(ValueError):
        if asynchronous:
            await service.store_async([item], **kwargs)
        else:
            service.store([item], **kwargs)
    assert created == []
    service.embedding_service.generate_embeddings_batch.assert_not_called()
    service.embedding_service.generate_embeddings_batch_async.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_multiple_explicit_state_updates_preserve_independent_constraint(
    monkeypatch, asynchronous
):
    old_source, new_source = uuid4(), uuid4()
    old = [
        _memory(1, "手册仍在校对。", [old_source]),
        _memory(2, "手册尚不能交印。", [old_source]),
        _memory(3, "印刷机损坏。", [old_source]),
    ]
    updates = [
        ExtractedMemory(
            memory_type="fact", content="手册校对完成。", operation="replace", target_memory_id=1
        ),
        ExtractedMemory(
            memory_type="fact", content="手册已交印刷室。", operation="replace", target_memory_id=2
        ),
    ]
    service, created = _persistence(monkeypatch, old, [])
    kwargs = {
        "source_event_id": new_source,
        "tenant_id": "tenant",
        "user_id": "user",
        "agent_id": "agent",
    }
    if asynchronous:
        await service.store_async(updates, **kwargs)
    else:
        service.store(updates, **kwargs)
    assert [m.supersedes_id for m in created] == [1, 2]
    assert all(m.valid_to is not None for m in old[:2])
    assert old[2].valid_to is None and old[2].superseded_by_id is None
    assert created[1].content == "手册已交印刷室。"


@pytest.mark.parametrize("ids", [[0], ["1"], [True], list(range(1, 10))])
def test_dependency_schema_rejects_unbounded_or_noninteger_ids(ids):
    with pytest.raises(ValidationError):
        ExtractedMemory(memory_type="fact", content="fact", context_memory_ids=ids)


def test_extractor_rejects_dependency_outside_actual_context():
    with pytest.raises(ValueError, match="来源依赖"):
        MemoryExtractor._validate_targets(
            [ExtractedMemory(memory_type="fact", content="fact", context_memory_ids=[2])],
            [_memory(1, "context")],
        )


def test_selected_raw_source_reaches_prompt_and_visible_citation_scope():
    event_id = uuid4()
    original = SourceEvent(
        str(event_id), "message", {"role": "user", "text": "海报印好了，我刚从店里领回来。"}, NOW
    )
    item = _item(_memory(1, "海报已印好。", [event_id]), [original])
    item.source_preview_required = True
    prompt, preview = ChatService.__new__(ChatService)._build_system_prompt(
        [item], intent=QueryIntent.TASK
    )
    visible = ChatService._visible_l0_sources([item], QueryIntent.TASK)
    assert "领回来" in preview and preview in prompt
    assert "领回来" in visible[str(event_id)][0]


def test_composed_evidence_is_withheld_when_one_required_source_is_missing():
    first, second = uuid4(), uuid4()
    source = SourceEvent(
        str(second), "message", {"role": "user", "text": "潮汐的字体是思源黑体。"}, NOW
    )
    item = _item(_memory(1, "海岸咖啡菜单的字体是思源黑体。", [second, first]), [source])
    item.source_preview_required = True
    service = RecallService.__new__(RecallService)
    fitted, compressed = service._fit_selected_evidence([item], 10000, True)
    assert fitted == [] and not compressed
    assert service._missing_required_sources([item]) == [str(first)]


def test_citation_after_semicolon_cannot_cover_previous_beef_claim():
    memory = _memory(1, "牛腩改放一点黑胡椒。", [uuid4()])
    item = _item(memory)
    item.source_spans = [
        SimpleNamespace(
            event_id=str(memory.source_event_ids[0]),
            field="text",
            start=0,
            end=3,
            quote="黑胡椒",
            match="value",
        )
    ]
    answer = "替代辣椒的调味是黑胡椒；这只是计划【M:1】。"
    before = ChatService._answer_citations(answer, [item])
    assert [c["citation_validity"] for c in before] == ["missing", "valid"]
    repaired = ChatService._apply_citation_assignments(
        answer, [item], [before[0]], [{"index": 0, "memory_ids": [1]}]
    )
    assert repaired == "替代辣椒的调味是黑胡椒【M:1】；这只是计划【M:1】。"


@pytest.mark.parametrize(
    "verdict,ids,allowed",
    [
        ("supported", [1], True),
        ("unsupported", [1], False),
        ("partial", [1], False),
        ("uncertain", [1], False),
        ("supported", [2], False),
    ],
)
def test_direct_citation_assignment_must_agree_with_semantic_review(verdict, ids, allowed):
    original = {"index": 0, "kind": "direct_fact", "memory_ids": [1]}
    guarded, rejected = ChatService._guard_inference_assignments(
        [original],
        [{"segment_index": 3}],
        [{"index": 3, "verdict": verdict, "memory_ids": ids}],
        require_direct_review=True,
    )
    assert rejected == (0 if allowed else 1)
    assert guarded[0]["memory_ids"] == ([1] if allowed else [])


def test_direct_citation_assignment_without_semantic_review_stays_unrepaired():
    guarded, rejected = ChatService._guard_inference_assignments(
        [{"index": 0, "kind": "direct_fact", "memory_ids": [1]}],
        [{"segment_index": 0}],
        [],
        require_direct_review=True,
    )
    assert rejected == 1 and guarded[0]["kind"] == "unsupported"


def test_shoe_absence_claim_is_not_automatically_exempted():
    item = _item(_memory(1, "新跑鞋尺码合适。"))
    answer = "新跑鞋尺码合适【M:1】。没有更多关于脚感的记录。"
    claims = ChatService._answer_citations(answer, [item])
    assert claims[-1]["requires_citation"]
    assert claims[-1]["citation_validity"] == "missing"


@pytest.mark.asyncio
async def test_selector_sources_and_final_sources_enforce_query_cutoff():
    event_id = uuid4()
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    service = RecallService.__new__(RecallService)
    service.session = session
    memory = _memory(1, "state", [event_id])
    await service._review_selector_sources_async([(memory, 0.8)], "tenant", "user", "agent", NOW)
    await EvidenceAssembler(session).attach_source_events_async(
        [_item(memory)], "tenant", "user", "agent", as_of=NOW
    )
    for call in session.execute.await_args_list:
        assert NOW in call.args[0].compile().params.values()


def test_long_selector_source_is_bounded_and_explicitly_marked_as_excerpt():
    event = _event(uuid4())
    event.content = {"role": "user", "text": "原文" * 6000}
    payload = RecallService._selector_source_event(event)
    assert payload["is_excerpt"] and payload["content"]["role"] == "user"
    assert len(payload["content"]["source_excerpt"]) == RecallService.max_selector_source_chars
    assert payload["message_time"] == NOW.isoformat()


@pytest.mark.asyncio
async def test_offline_citation_review_receives_actual_delivered_l0_and_requirements(monkeypatch):
    first, second = uuid4(), uuid4()
    sources = [
        SourceEvent(
            str(first), "message", {"role": "user", "text": "海岸咖啡菜单项目代号是潮汐。"}, NOW
        ),
        SourceEvent(
            str(second), "message", {"role": "user", "text": "潮汐字体定为思源黑体。"}, NOW
        ),
    ]
    item = _item(_memory(1, "海岸咖啡菜单潮汐字体为思源黑体。", [first, second]), sources)
    item.source_preview_required = True
    requirements = [{"need": "项目字体", "answer_ids": [1], "bridge_ids": []}]
    repair = AsyncMock(return_value=("字体是思源黑体【M:1】。", None, False))

    class FakeChat:
        _build_system_prompt = ChatService._build_system_prompt
        _visible_l0_sources = staticmethod(ChatService._visible_l0_sources)
        _repair_missing_citations = repair
        _current_answer_citations = staticmethod(lambda *_args: [])

        def __init__(self, _session):
            pass

        async def _generate_reply(self, *_args, **_kwargs):
            return "字体是思源黑体【M:1】。", None

    async def recall(**kwargs):
        kwargs["diagnostics"].update(
            {"retrieval_status": "completed", "selection_requirements": requirements}
        )
        return [item], QueryIntent.TASK, 0.9

    monkeypatch.setattr(runner_module, "ChatService", FakeChat)
    runner = runner_module.EvaluationRunner(
        SimpleNamespace(session=object()),
        SimpleNamespace(recall_async=recall),
        mode="full",
    )
    query = Query(
        query_id="bridge",
        tenant_id="tenant",
        user_id="user",
        query_text="海岸咖啡菜单字体是什么？",
        expected_memory_keywords=[],
        scenario=ScenarioType.MULTI_HOP,
        metadata=None,
        as_of=NOW,
    )
    result = (await runner._run_recall_phase([query], verbose=False))[0]
    assert result.is_success, result.error
    kwargs = repair.await_args.kwargs
    assert "项目代号是潮汐" in kwargs["evidence_block"]
    assert "字体定为思源黑体" in kwargs["evidence_block"]
    assert set(kwargs["visible_l0_sources"]) == {str(first), str(second)}
    assert kwargs["selection_requirements"] == requirements
    assert kwargs["as_of"] == NOW


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["no_evidence", "evidence_over_budget"])
async def test_offline_answers_share_empty_policy_and_bundle_rejection(monkeypatch, status):
    prompts, generated = [], []

    class FakeChat:
        _build_system_prompt = ChatService._build_system_prompt
        _visible_l0_sources = staticmethod(ChatService._visible_l0_sources)

        def __init__(self, _session):
            pass

        async def _generate_reply(self, prompt, *_args, **_kwargs):
            prompts.append(prompt)
            generated.append(True)
            return "现有信息无法确认种子数量。", None

    async def recall(**kwargs):
        kwargs["diagnostics"].update({"retrieval_status": status})
        return [], QueryIntent.TASK, 0.9

    monkeypatch.setattr(runner_module, "ChatService", FakeChat)
    runner = runner_module.EvaluationRunner(
        SimpleNamespace(session=object()), SimpleNamespace(recall_async=recall), mode="full"
    )
    query = Query(
        query_id="abstention",
        tenant_id="tenant",
        user_id="user",
        query_text="邻居给了我几包种子？",
        expected_memory_keywords=[],
        scenario=ScenarioType.ABSTENTION,
        metadata=None,
    )
    result = (await runner._run_recall_phase([query], verbose=False))[0]
    assert result.is_success, result.error
    if status == "no_evidence":
        assert ANSWER_AVAILABILITY_RULES in prompts[0]
    else:
        assert not generated and result.answer == rejected_evidence_reply({"status": status})
