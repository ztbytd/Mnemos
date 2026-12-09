"""Program answers must be exact delivered originals, never model-picked fragments."""
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.chat.answer_plan import render_plan, validate_plan
from mnemos.core.chat.service import ChatService, ChatStreamContext
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import QueryIntent, TemporalFocus


QUESTION = "备用琴弦放在哪里？"
AT = datetime(2026, 3, 15, tzinfo=UTC)
EVENT = "11111111-1111-4111-8111-111111111111"


def fixture(text="排练时我的备用琴弦收在黑色小包里。"):
    event = NS(event_id=EVENT, event_type="message", created_at=AT,
               content={"role": "user", "text": text})
    memory = NS(id=1, content=text, memory_type="fact", confidence=.9,
                valid_to=None, valid_from=AT, created_at=AT, source_event_ids=[EVENT])
    item = NS(memory=memory, evidence_role="answer", source_events=[event], source_preview_required=True,
              source_ref=NS(event_ids=[EVENT], created_at=AT), rank_score=.9)
    plan = {"basis": "recorded", "live_request_quote": None, "form": "source",
            "sources": [{"memory_id": 1, "event_id": EVENT}], "risks": []}
    args = dict(query=QUESTION, selected=[(memory, .9)], sources={1: [{**vars(event), "created_at": AT.isoformat()}]},
                status="selected", requirements=[{"need": "location", "answer_ids": [1], "bridge_ids": []}],
                roles={1: "answer"}, checks=[{"memory_id": 1, "identity": "direct",
                "verdict": "supported", "bridge_ids": [], "evidence_quotes": [
                    {"memory_id": 1, "event_id": EVENT, "quote": text}]}])
    visible = ChatService._visible_l0_sources([item], QueryIntent.HISTORY)
    return item, plan, args, visible


@pytest.mark.parametrize("text", [
    "家里那本手写菜谱我放在厨房第二层抽屉。",
    "读书会原先一直在南馆二层。",
    "备用琴弦不在黑色小包里，计划明天放进去。",
    "大家商量后改成六点半开席，已经发群里了。",
    "今天还没到货。",
])
def test_whole_source_preserves_negation_time_and_qualifiers(text):
    item, plan, args, visible = fixture(text)
    checked = validate_plan(plan, **args)
    answer = render_plan(checked, question=QUESTION, recalled=[item], visible=visible, as_of=AT + timedelta(days=30))
    assert answer == f"按你此前的记录，原话是：“{text}”【M:1】"
    assert "大家已确认" not in answer


@pytest.mark.parametrize("change", ["unselected", "foreign", "partial", "bridge", "inference", "multiple", "other_original"])
def test_plan_rejects_unsafe_source_paths(change):
    item, plan, args, visible = fixture()
    if change == "unselected": plan["sources"][0]["memory_id"] = 2
    if change == "foreign": plan["sources"][0]["event_id"] = "another-user-event"
    if change == "partial": args["status"] = "partial"
    if change == "bridge": args["checks"][0]["identity"] = "resolved"
    if change == "inference": plan["risks"] = ["inference"]
    if change == "multiple": args["requirements"] *= 2
    if change == "other_original": args["checks"][0]["evidence_quotes"].append({"event_id": "other"})
    with pytest.raises(ValueError): validate_plan(plan, **args)


@pytest.mark.parametrize("change", ["hidden", "truncated", "unlinked", "future", "assistant", "history", "marker", "question"])
def test_render_fails_closed_when_delivery_or_context_changes(change):
    item, plan, args, visible = fixture()
    checked = validate_plan(plan, **args)
    options = dict(question=QUESTION, recalled=[item], visible=visible, as_of=AT)
    if change == "hidden": options["visible"] = {}
    if change == "truncated": options["visible"] = {EVENT: ["黑色小包"]}
    if change == "unlinked": item.source_ref.event_ids = []
    if change == "future": item.source_events[0].created_at += timedelta(days=1)
    if change == "assistant": item.source_events[0].content["role"] = "assistant"
    if change == "history": options["history"] = [{"role": "user", "content": "刚改放到抽屉"}]
    if change == "marker": item.source_events[0].content["text"] += "【M:2】"
    if change == "question": options["question"] = "另一个问题"
    assert render_plan(checked, **options) is None


def test_live_and_unknown_are_scoped_abstentions_not_entity_denials():
    item, plan, args, visible = fixture()
    plan.update(basis="live", form="unknown", live_request_quote="实时确认")
    with pytest.raises(ValueError): validate_plan(plan, **args)
    args["query"] = "请实时确认琴弦此刻还在包里吗？"
    checked = validate_plan(plan, **args)
    assert "实时核实" in render_plan(checked, question=args["query"], recalled=[item], visible=visible)
    plan.update(basis="recorded", form="unknown", live_request_quote=None, sources=[], risks=["inference"])
    args.update(selected=[], query="那个展览的票价是多少？【M:9】")
    checked = validate_plan(plan, **args)
    answer = render_plan(checked, question=args["query"], recalled=[], visible={})
    assert "对象" not in answer and "【" not in answer
    assert "无法确认" in answer


def test_selector_validates_plan_in_existing_selection_call():
    item, plan, args, visible = fixture()
    payload = dict(answer_ids=[1], bridge_ids=[], partial_ids=[], contradiction_ids=[],
                   requirements=args["requirements"], support_checks=args["checks"], answer_plan=plan)
    create = Mock(return_value=NS(choices=[NS(message=NS(content=json.dumps(payload)))], usage=None))
    selector = EvidenceSelector(client=NS(chat=NS(completions=NS(create=create))), model="test")
    selected, status = selector.select(QUESTION, "目前的位置", TemporalFocus.UNKNOWN,
        args["selected"], set(), source_events_by_candidate=args["sources"])
    assert status == "selected" and selected == args["selected"]
    assert selector.last_answer_plan["question"] == QUESTION
    assert selector.last_answer_plan["basis"] == "recorded"
    assert create.call_count == 1


@pytest.mark.parametrize("bad_plan", ["inference", "unknown", "foreign", "malformed"])
def test_bad_fast_path_cannot_discard_verified_evidence_or_retry_selection(bad_plan):
    item, plan, args, visible = fixture()
    if bad_plan == "inference": plan["risks"] = ["inference"]
    if bad_plan == "unknown": plan["form"] = "unknown"
    if bad_plan == "foreign": plan["sources"][0]["event_id"] = "foreign-event"
    if bad_plan == "malformed": plan = []
    payload = dict(answer_ids=[1], bridge_ids=[], partial_ids=[], contradiction_ids=[],
                   requirements=args["requirements"], support_checks=args["checks"], answer_plan=plan)
    create = Mock(return_value=NS(choices=[NS(message=NS(content=json.dumps(payload)))], usage=None))
    selector = EvidenceSelector(client=NS(chat=NS(completions=NS(create=create))), model="test")
    selected, status = selector.select(QUESTION, None, TemporalFocus.UNKNOWN,
        args["selected"], set(), source_events_by_candidate=args["sources"])
    assert status == "selected" and selected == args["selected"]
    assert create.call_count == 1 and selector.last_answer_plan_error
    if bad_plan in ("inference", "unknown"):
        assert selector.last_answer_plan["form"] == "compose"
    else:
        assert selector.last_answer_plan is None
    selector.select(QUESTION, None, TemporalFocus.UNKNOWN, [], set())
    assert selector.last_answer_plan is None and selector.last_answer_plan_error is None


@pytest.mark.asyncio
async def test_program_reply_bypasses_models_but_tampered_reply_does_not():
    item, plan, args, visible = fixture()
    checked = validate_plan(plan, **args)
    service = ChatService.__new__(ChatService)
    service._review_answer_citations = AsyncMock(return_value=("reviewed", None, False))
    reply = service._program_answer(checked, question=QUESTION, recalled=[item], visible=visible)
    kwargs = dict(question=QUESTION, answer_plan=checked, visible_l0_sources=visible)
    assert await service._repair_missing_citations(reply, [item], **kwargs) == (reply, None, False)
    service._review_answer_citations.assert_not_awaited()
    await service._repair_missing_citations(reply + "大家都已确认。", [item], **kwargs)
    service._review_answer_citations.assert_awaited_once()


@pytest.mark.asyncio
async def test_compose_plan_has_one_semantic_review_without_scope_rewrite():
    service = ChatService.__new__(ChatService)
    service.citation_repair_diagnostic = {"answer_scope": {"status": "unnecessary_uncertainty"}}
    service._review_answer_citations = AsyncMock(return_value=("complex answer", None, False))
    plan = {"question": QUESTION, "form": "compose", "basis": "recorded", "risks": ["inference"]}
    result = await service._repair_missing_citations("complex answer", [], question=QUESTION,
                                                    answer_plan=plan, evidence_block="evidence")
    assert result[0] == "complex answer"
    service._review_answer_citations.assert_awaited_once()


@pytest.mark.asyncio
async def test_normal_and_stream_chat_share_program_answer_without_model():
    item, plan, args, visible = fixture()
    checked = validate_plan(plan, **args)
    service = ChatService.__new__(ChatService)
    service.has_api_key = False
    service.last_visible_l0_sources = visible
    service._serialize_recalled = lambda item: {"id": item.memory.id}
    diagnostic = {"status": "completed", "answer_plan": checked}
    service._recall_and_build_prompt = AsyncMock(return_value=([item], 1., "prompt", "evidence", diagnostic))
    service._generate_reply = AsyncMock(side_effect=AssertionError("must not generate"))
    service._review_answer_citations = AsyncMock(side_effect=AssertionError("must not review"))
    result = await service.chat_async(tenant_id="t", user_id="u", message=QUESTION, write_back=False)
    context = ChatStreamContext(tenant_id="t", user_id="u", agent_id="a", message=QUESTION,
        session_id=None, history=None, started_at=time.time(), system_prompt="prompt", recalled=[item],
        injected_preview="evidence", recall_ms=1., write_event_id=None, extraction_queued=False,
        memory_status=None, retrieval_diagnostic=diagnostic, visible_l0_sources=visible)
    updates = [u async for u in service.generate_reply_stream(context)]
    streamed = await service.complete_stream_async(context, reply=updates[-1]["reply"], token_usage=None, llm_ms=0.)
    assert result["reply"] == streamed["reply"] == updates[0]["text"]
    assert result["citation_repair_diagnostic"]["review_attempts"] == 0
    assert result["citation_repair_diagnostic"]["coverage_status"] == "not_checked"
    service._generate_reply.assert_not_awaited()
    service._review_answer_citations.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluation_uses_same_plan_and_zero_generation_calls(monkeypatch):
    from evaluation.datasets.base import Query, ScenarioType
    from evaluation.runner import EvaluationRunner

    item, plan, args, visible = fixture()
    checked = validate_plan(plan, **args)
    async def recall(**kwargs):
        kwargs["diagnostics"].update(answer_plan=checked, retrieval_status="completed")
        return [item], QueryIntent.HISTORY, .9
    generate = AsyncMock(side_effect=AssertionError("must not generate"))
    review = AsyncMock(side_effect=AssertionError("must not review"))
    monkeypatch.setattr(ChatService, "_generate_reply", generate)
    monkeypatch.setattr(ChatService, "_review_answer_citations", review)
    runner = EvaluationRunner(NS(session=object()), NS(recall_async=recall), mode="full")
    query = Query("q", "t", "u", QUESTION, [], ScenarioType.SIMPLE_RECALL, None, as_of=AT)
    row = (await runner._run_recall_phase([query], verbose=False))[0]
    assert row.is_success, row.error
    assert row.answer == render_plan(checked, question=QUESTION, recalled=[item], visible=visible, as_of=AT)
    assert row.citation_repair_diagnostic["status"] == "program_verified"
    generate.assert_not_awaited()
    review.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["insufficient_evidence", "evidence_unavailable"])
async def test_evaluation_does_not_generate_or_review_program_failure_reply(monkeypatch, status):
    from evaluation.datasets.base import Query, ScenarioType
    from evaluation.runner import EvaluationRunner
    from mnemos.core.chat.service import rejected_evidence_reply
    item, _, _, _ = fixture()
    async def recall(**kwargs):
        kwargs["diagnostics"].update(retrieval_status=status)
        return [item], QueryIntent.TASK, .9
    generate = AsyncMock(side_effect=AssertionError("must not generate"))
    repair = AsyncMock(side_effect=AssertionError("must not review a program status"))
    monkeypatch.setattr(ChatService, "_generate_reply", generate)
    monkeypatch.setattr(ChatService, "_repair_missing_citations", repair)
    runner = EvaluationRunner(NS(session=object()), NS(recall_async=recall), mode="vector_only")
    query = Query("q", "t", "u", QUESTION, [], ScenarioType.SIMPLE_RECALL, None, as_of=AT)
    row = (await runner._run_recall_phase([query], verbose=False))[0]
    assert row.is_success, row.error
    assert row.answer == rejected_evidence_reply({"status": status})
    assert row.citation_repair_diagnostic["status"] == "skipped_evidence_rejected"
    generate.assert_not_awaited()
    repair.assert_not_awaited()
