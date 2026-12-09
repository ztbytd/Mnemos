"""Exact L0 offsets and answer citations keep their limitations visible."""

from datetime import UTC, datetime
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.citation_segments import answer_segments
from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.intent import QueryIntent
from mnemos.core.retrieval.evidence import EvidenceAssembler, SourceSpan


def test_source_span_quotes_only_original_characters():
    event_id = uuid4()
    now = datetime(2026, 4, 1, tzinfo=UTC)
    raw = SimpleNamespace(
        event_id=event_id, event_type="message",
        content={"role": "user", "text": "我在春天计划去杭州，后来改成苏州。"},
        created_at=now, tenant_id="t", user_id="u", agent_id="a",
    )
    memory = SimpleNamespace(
        source_event_ids=[event_id], content="计划目的地是苏州",
        structured_data={"subject": "trip", "value": "苏州"},
    )
    item = SimpleNamespace(memory=memory, source_events=[], source_spans=[])

    EvidenceAssembler._attach_source_events([item], [raw], "t", "u", "a")

    span = item.source_spans[0]
    assert span.match == "value"
    assert span.quote == raw.content[span.field][span.start:span.end]
    assert "苏州" in span.quote
    assert span.event_id == str(event_id)


def test_claim_map_rejects_unseen_id_and_bridge_only():
    answer = SimpleNamespace(
        memory=SimpleNamespace(id=1), evidence_role="answer",
        source_spans=[SourceSpan("source-1", "text", 0, 2, "原话", "value")],
    )
    bridge = SimpleNamespace(
        memory=SimpleNamespace(id=2), evidence_role="bridge", source_spans=[],
    )
    reply = "目的地是苏州【M:1】。负责人未知【M:2】。还有别的结论【M:99】。"

    result = ChatService._answer_citations(reply, [answer, bridge])

    assert [entry["status"] for entry in result] == [
        "linked", "bridge_context", "invalid_id",
    ]
    assert result[0]["source_spans"][0]["quote"] == "原话"
    assert result[2]["invalid_memory_ids"] == [99]


def test_original_event_id_is_a_link_even_without_model_marker():
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_events=[SimpleNamespace(
            event_id=event_id,
            content={"text": "完整原话说明了一个事实。"},
        )],
        source_spans=[SourceSpan(
            event_id, "text", 0, len("完整原话说明了一个事实。"),
            "完整原话说明了一个事实。", "source_link",
        )],
    )

    result = ChatService._answer_citations(f"原始事件 {event_id} 记载了原话。", [item])

    assert result[0]["status"] == "l0_id_mentioned"
    assert result[0]["memory_ids"] == [3]
    assert result[0]["direct_source_event_ids"] == [event_id]


def test_explicit_l0_marker_is_checked_and_removed_from_display_claim():
    event_id = str(uuid4())
    other_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_events=[SimpleNamespace(event_id=event_id, content={"text": "原话内容。"})],
        source_spans=[SourceSpan(event_id, "text", 0, 5, "原话内容。", "value")],
    )

    valid = ChatService._answer_citations(f"原话内容【L0:{event_id}】。", [item])[0]
    uppercase = ChatService._answer_citations(
        f"原话内容【L0:{event_id.upper()}】。", [item],
    )[0]
    invalid = ChatService._answer_citations(f"原话内容【L0:{other_id}】。", [item])[0]

    assert valid["status"] == "l0_id_mentioned"
    assert valid["claim"] == "原话内容。"
    assert uppercase["citation_validity"] == "valid"
    assert invalid["citation_validity"] == "invalid"
    assert invalid["invalid_source_event_ids"] == [other_id]


@pytest.mark.parametrize("combined", [False, True])
def test_malformed_l0_marker_is_not_validated_by_its_embedded_uuid(combined):
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_events=[SimpleNamespace(event_id=event_id, content={"text": "原话内容。"})],
        source_spans=[SourceSpan(event_id, "text", 0, 5, "原话内容。", "value")],
    )
    marker = f"【M:3；L0: {event_id}】" if combined else f"【L0: {event_id}】"
    reply = f"原话内容。{marker}下一个事实【M:3】。"

    segments = answer_segments(reply)
    assert len(segments) == 2
    assert marker in segments[0].text
    first = ChatService._answer_citations(reply, [item])[0]
    assert first["status"] == "invalid_format"
    assert first["citation_validity"] == "invalid"
    assert first["invalid_citation_markers"] == [marker]
    assert first["direct_source_event_ids"] == []


@pytest.mark.asyncio
async def test_repair_normalizes_only_unambiguous_l0_marker_spacing(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_events=[SimpleNamespace(event_id=event_id, content={"text": "原话内容。"})],
        source_spans=[SourceSpan(event_id, "text", 0, 5, "原话内容。", "value")],
    )
    service = ChatService.__new__(ChatService)
    malformed = f"原话内容【L0: {event_id}】。"
    repaired, usage, applied = await service._repair_missing_citations(
        malformed, [item],
    )

    assert (repaired, usage, applied) == (f"原话内容【L0:{event_id}】。", None, True)
    assert service.citation_repair_diagnostic["status"] == "format_normalized"
    assert service.citation_repair_diagnostic["normalized_marker_count"] == 1
    assert ChatService._answer_citations(repaired, [item])[0]["citation_validity"] == "valid"
    assert ChatService._normalize_citation_markers("【L0: other】") == ("【L0: other】", 0)


def test_compound_memory_and_l0_marker_stays_atomic_and_checks_both_ids():
    event_id = str(uuid4())
    other_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_events=[SimpleNamespace(event_id=event_id, content={"text": "原话内容。"})],
        source_spans=[SourceSpan(event_id, "text", 0, 5, "原话内容。", "value")],
    )
    reply = f"原话内容【M:3；L0:{event_id}】；结论待核对【M:3】。"
    segments = answer_segments(reply)
    assert len(segments) == 2
    assert segments[0].text == f"原话内容【M:3；L0:{event_id}】；"
    citations = ChatService._answer_citations(reply, [item])
    assert citations[0]["claim"] == "原话内容；"
    assert citations[0]["memory_ids"] == [3]
    assert citations[0]["citation_validity"] == "valid"
    invalid = ChatService._answer_citations(
        f"原话内容【M:3；L0:{other_id}】。", [item],
    )[0]
    assert invalid["invalid_source_event_ids"] == [other_id]
    assert invalid["citation_validity"] == "invalid"


def test_l0_citation_distinguishes_unread_hidden_and_visible_source():
    event_id = str(uuid4())
    source = SimpleNamespace(
        event_id=event_id,
        content={"text": "隐藏的前句。可见的关系句。"},
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="answer",
        source_ref=SimpleNamespace(event_ids=[event_id]),
        source_events=[source], source_spans=[],
    )
    reply = f"关系句【M:3；L0:{event_id}】。"

    hidden = ChatService._answer_citations(reply, [item], {})[0]
    visible = ChatService._answer_citations(
        reply, [item], {event_id: ['{"text": "…可见的关系句。"}']},
    )[0]
    item.source_events = []
    unread = ChatService._answer_citations(reply, [item], {})[0]

    assert (hidden["status"], hidden["citation_validity"]) == (
        "source_not_visible", "invalid",
    )
    assert hidden["not_visible_source_event_ids"] == [event_id]
    assert (visible["status"], visible["citation_validity"]) == (
        "l0_id_mentioned", "valid",
    )
    assert (unread["status"], unread["citation_validity"]) == (
        "source_unavailable", "invalid",
    )
    assert unread["unread_source_event_ids"] == [event_id]


def test_identical_original_quotes_do_not_silently_choose_a_memory():
    items = [
        SimpleNamespace(
            memory=SimpleNamespace(id=memory_id), evidence_role="answer",
            source_events=[SimpleNamespace(
                event_id=str(uuid4()), content={"text": "原话内容完全相同。"},
            )],
            source_spans=[],
        )
        for memory_id in (3, 4)
    ]

    result = ChatService._answer_citations("原文：原话内容完全相同。", items)[0]

    assert result["status"] == "ambiguous_source"
    assert result["citation_validity"] == "missing"
    assert result["ambiguous_memory_ids"] == [3, 4]


def test_memory_marker_without_recalled_memory_is_invalid():
    result = ChatService._answer_citations("这是编造的来源【M:42】。", [])
    assert result[0]["status"] == "invalid_id"
    assert result[0]["invalid_memory_ids"] == [42]
    assert ChatService._answer_citations("请提供更多信息。", []) == []


def test_quoted_period_keeps_original_and_citation_in_one_segment():
    reply = "原文：\u201c我养的乌龟叫小桔。\u201d【M:3】\n**结论**\n这还需核对。"
    segments = answer_segments(reply)

    assert [item.text for item in segments] == [
        "原文：\u201c我养的乌龟叫小桔。\u201d【M:3】", "**结论**", "这还需核对。",
    ]
    assert [item.kind for item in segments] == ["claim", "heading", "claim"]
    assert all(reply[item.start:item.end] == item.text for item in segments)


def test_marker_after_punctuation_and_space_stays_with_claim():
    segments = answer_segments("答案是苏州。 【M:7】后续待确认。")
    assert [item.text for item in segments] == [
        "答案是苏州。 【M:7】", "后续待确认。",
    ]


def test_semicolon_separates_atomic_claims_outside_quotes():
    reply = "原文是“旧值；新值”【M:2】；当前值是新值【M:3】。"
    segments = answer_segments(reply)
    assert [item.text for item in segments] == [
        "原文是“旧值；新值”【M:2】；", "当前值是新值【M:3】。",
    ]
    assert all(reply[item.start:item.end] == item.text for item in segments)


def test_citation_contract_separates_structure_pointer_and_support():
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=3), evidence_role="partial",
        source_events=[SimpleNamespace(
            event_id=event_id, content={"text": "我养的乌龟叫小桔。"},
        )],
        source_spans=[SourceSpan(
            event_id, "text", 0, len("我养的乌龟叫小桔。"),
            "我养的乌龟叫小桔。", "value",
        )],
    )
    reply = (
        "**核对结果**\n"
        f"事件 {event_id} 原文：\u201c我养的乌龟叫小桔。\u201d【M:3】\n"
        "但谁取的名字无法确认。"
    )

    result = ChatService._answer_citations(reply, [item])

    assert [entry["status"] for entry in result] == [
        "not_claim", "partial", "uncited",
    ]
    assert result[0]["citation_validity"] == "not_required"
    assert result[1]["citation_validity"] == "valid"
    assert result[1]["source_role_status"] == "partial"
    assert result[1]["claim_support_verdict"] == "not_checked"
    assert result[1]["evidence_refs"][0]["source_event_ids"] == [event_id]
    assert result[2]["citation_validity"] == "missing"
    assert all(reply[x["start"]:x["end"]] for x in result)


def test_mapping_inserts_valid_markers_without_rewriting_answer():
    answer = SimpleNamespace(
        memory=SimpleNamespace(id=1), evidence_role="answer",
        source_spans=[SourceSpan("event-1", "text", 0, 2, "苏州", "value")],
    )
    original = "**结论**\n目的地是苏州。负责人是李明【M:1】。"
    missing = [item for item in ChatService._answer_citations(original, [answer])
               if item["citation_validity"] == "missing"]

    assert ChatService._apply_citation_assignments(
        original, [answer], missing, [{"index": 0, "memory_ids": [1]}],
    ) == (
        "**结论**\n目的地是苏州【M:1】。负责人是李明【M:1】。"
    )
    assert ChatService._apply_citation_assignments(
        original, [answer], missing, [{"index": 0, "memory_ids": [99]}],
    ) is None
    assert ChatService._apply_citation_assignments(
        original, [answer], missing, [{"index": 1, "memory_ids": [1]}],
    ) is None
    assert ChatService._apply_citation_assignments(
        original, [answer], missing, [{"index": 0, "memory_ids": ["1"]}],
    ) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge_role", ["bridge", "answer"])
async def test_review_adds_missing_bridge_source_to_already_cited_compound_claim(
    monkeypatch, bridge_role,
):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    bridge = SimpleNamespace(
        memory=SimpleNamespace(
            id=1, content="晨桥项目交付到苏州",
            structured_data={"attribute": "delivery_city", "value": "苏州"},
        ),
        evidence_role=bridge_role, source_events=[],
        source_spans=[SourceSpan("event-1", "text", 0, 2, "苏州", "value")],
    )
    answer = SimpleNamespace(
        memory=SimpleNamespace(id=2, content="晨桥项目由李明负责"),
        evidence_role="answer", source_events=[],
        source_spans=[SourceSpan("event-2", "text", 0, 2, "李明", "value")],
    )
    visible = {}
    quotes = []
    for item, text in [(bridge, "晨桥项目交付到苏州"), (answer, "晨桥项目由李明负责")]:
        eid = str(uuid4())
        item.source_ref = SimpleNamespace(event_ids=[eid])
        item.source_events = [SimpleNamespace(event_id=eid, content={"role": "user", "text": text})]
        visible[eid] = [json.dumps(item.source_events[0].content, ensure_ascii=False)]
        quotes.append({"memory_id": item.memory.id, "event_id": eid, "quote": text})
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                    "coverage": {"status": "complete", "missing_elements": []},
                    "claim_checks": [
                        {"index": 0, "kind": "direct_fact", "verdict": "supported", "memory_ids": [1, 2], "evidence_quotes": quotes},
                    ],
                })))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply = "交付地为苏州的晨桥项目由李明负责【M:2】。"

    reviewed, _usage, applied = await service._repair_missing_citations(
        reply, [bridge, answer], question="交付到苏州的项目由谁负责？",
        evidence_block=json.dumps(visible, ensure_ascii=False), visible_l0_sources=visible,
    )

    assert applied is True
    assert reviewed == "交付地为苏州的晨桥项目由李明负责【M:2】【M:1】。"
    assert service.citation_repair_diagnostic["under_cited_before"] == 1
    assert service.citation_repair_diagnostic["under_cited_after"] == 0
    assert service._current_answer_citations(reviewed, [bridge, answer])[0][
        "missing_support_memory_ids"
    ] == []
    payload = json.loads(captured["messages"][1]["content"])
    assert payload["segments"][0]["cited_memory_ids"] == [2]


def test_reviewed_bridge_dependency_does_not_require_literal_value_in_claim():
    bridge = SimpleNamespace(
        memory=SimpleNamespace(id=1, structured_data={"value": "苏州"}),
        evidence_role="bridge", source_events=[],
        source_spans=[SourceSpan("event-1", "text", 0, 2, "苏州", "value")],
    )
    answer = SimpleNamespace(
        memory=SimpleNamespace(id=2), evidence_role="answer", source_events=[],
        source_spans=[SourceSpan("event-2", "text", 0, 2, "李明", "value")],
    )
    reply = "晨桥项目由李明负责【M:2】。"
    checks = [{
        "index": 0, "claim": "晨桥项目由李明负责。",
        "verdict": "supported", "memory_ids": [1, 2],
    }]

    candidate, gaps = ChatService._supplement_reviewed_citations(
        reply, [bridge, answer], checks, None,
    )

    assert candidate is None
    assert gaps[0]["missing_memory_ids"] == [1]


def test_repair_rejects_bridge_as_an_answer_source():
    bridge = SimpleNamespace(
        memory=SimpleNamespace(id=2), evidence_role="bridge", source_spans=[],
    )
    original = "负责人是李明。"
    missing = ChatService._answer_citations(original, [bridge])
    assert ChatService._apply_citation_assignments(
        original, [bridge], missing, [{"index": 0, "memory_ids": [2]}],
    ) is None


@pytest.mark.asyncio
async def test_one_mapping_call_applies_only_valid_source_ids(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="目的地是苏州"),
        evidence_role="answer", source_events=[],
        source_spans=[SourceSpan("event-7", "text", 0, 2, "苏州", "value")],
    )
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=(
                    '{"claim_checks":[{"index":0,"kind":"direct_fact","verdict":"supported","memory_ids":[7]}]}'
                )))],
                usage=SimpleNamespace(prompt_tokens=21, completion_tokens=12),
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())

    reply, usage, applied = await ChatService.__new__(ChatService)._repair_missing_citations(
        "目的地是苏州。", [item],
    )

    assert reply == "目的地是苏州【M:7】。"
    assert usage == {"prompt": 21, "completion": 12}
    assert applied is True
    assert captured["model"] == "configured-chat"


@pytest.mark.asyncio
async def test_invalid_mapping_preserves_original_reply(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="目的地是苏州"),
        evidence_role="answer", source_events=[], source_spans=[],
    )

    class FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=(
                    '{"claim_checks":[{"index":0,"kind":"direct_fact","verdict":"supported","memory_ids":[99]}]}'
                )))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())

    reply, usage, applied = await ChatService.__new__(ChatService)._repair_missing_citations(
        "目的地是苏州。", [item],
    )

    assert reply == "目的地是苏州。"
    assert usage is None
    assert applied is False


@pytest.mark.asyncio
async def test_nonfactual_review_records_resolution_without_inserting_a_marker(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="目的地是苏州"),
        evidence_role="answer", source_events=[], source_spans=[],
    )
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=(
                    '{"coverage":{"status":"complete","missing_elements":[]},'
                    '"claim_checks":[{"index":0,"kind":"nonfactual","verdict":"nonfactual","memory_ids":[]}]}'
                )))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply, _usage, applied = await service._repair_missing_citations(
        "如果方便，可以继续讨论。", [item], question="目的地是哪里？",
    )

    assert reply == "如果方便，可以继续讨论。"
    assert applied is True
    assert service.citation_repair_diagnostic["status"] == "applied"
    assert service.citation_repair_diagnostic["before_missing"] == 1
    assert service.citation_repair_diagnostic["after_missing"] == 0
    assert service.citation_repair_diagnostic["resolved"] == 1
    assert service._current_answer_citations(reply, [item])[0]["citation_validity"] == "not_required"
    assert "claim_checks" in captured["messages"][0]["content"]


@pytest.mark.asyncio
async def test_current_user_statement_is_attributed_without_memory_citation(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="项目负责人是姜宛"),
        evidence_role="answer", source_events=[], source_spans=[],
    )
    quote = "项目负责人后来改为陆晴，姜宛不再负责。"

    class FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                    "coverage": {"status": "complete", "missing_elements": []},
                    "claim_checks": [{"index": 0, "kind": "current_input", "verdict": "current_input",
                                      "memory_ids": [], "source_quote": quote}],
                })))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply = "好的，你刚说项目负责人后来改为陆晴，姜宛不再负责。"
    reviewed, _usage, applied = await service._repair_missing_citations(
        reply, [item], question=quote,
    )

    assert (reviewed, applied) == (reply, True), service.citation_repair_diagnostic
    assert service.citation_repair_diagnostic["after_missing"] == 0
    citation = service._current_answer_citations(reply, [item])[0]
    assert citation["status"] == "current_input"
    assert citation["citation_validity"] == "not_required"
    assert citation["claim_support_verdict"] == "current_input"
    assert citation["current_input_quote"] == quote


def test_current_input_classification_requires_exact_user_quote_and_matching_review():
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7), evidence_role="answer",
        source_events=[], source_spans=[],
    )
    reply = "你刚说项目负责人改为陆晴。"
    missing = ChatService._answer_citations(reply, [item])
    assertion = "项目负责人改为陆晴。"
    mapping = [{"index": 0, "kind": "current_input", "memory_ids": [],
                "source_quote": assertion}]
    check = [{"index": 0, "verdict": "current_input", "memory_ids": [],
              "source_quote": assertion}]

    for question, checks in [
        ("负责人是谁？", check),
        (assertion, []),
    ]:
        candidate, reason, _ = ChatService._evaluate_citation_assignments(
            reply, [item], missing, mapping, question=question, claim_review=checks,
        )
        assert candidate is None
        assert reason == "invalid_current_input"
    assert missing[0]["citation_validity"] == "missing"


def test_partial_scope_inference_keeps_unresolved_claim_visible():
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="计划交付到苏州"),
        evidence_role="answer", source_events=[],
        source_spans=[SourceSpan("event-7", "text", 0, 2, "苏州", "value")],
    )
    reply = "计划交付到苏州。尚不能确认已经交付。"
    missing = [item for item in ChatService._answer_citations(reply, [item])
               if item["citation_validity"] == "missing"]
    candidate, reason, annotations = ChatService._evaluate_citation_assignments(
        reply, [item], missing,
        [
            {"index": 0, "kind": "direct_fact", "memory_ids": [7]},
            {"index": 1, "kind": "unsupported", "memory_ids": []},
        ],
    )
    assert reason == "applied"
    assert candidate == "计划交付到苏州【M:7】。尚不能确认已经交付。"
    after = ChatService._annotate_citations(
        ChatService._answer_citations(candidate, [item]), annotations,
    )
    assert [entry["citation_validity"] for entry in after] == ["valid", "missing"]


def test_contradicting_evidence_can_be_a_scope_inference_premise_only():
    item = SimpleNamespace(
        memory=SimpleNamespace(id=8, content="原文与主张不一致"),
        evidence_role="contradiction", source_events=[],
        source_spans=[SourceSpan("event-8", "text", 0, 2, "原文", "value")],
    )
    reply = "因此无法确认完整主张。"
    missing = ChatService._answer_citations(reply, [item])
    candidate, reason, annotations = ChatService._evaluate_citation_assignments(
        reply, [item], missing,
        [{"index": 0, "kind": "scope_inference", "memory_ids": [8]}],
    )
    assert reason == "applied"
    assert candidate == "因此无法确认完整主张【M:8】。"
    reviewed = ChatService._annotate_citations(
        ChatService._answer_citations(candidate, [item]), annotations,
    )
    assert reviewed[0]["status"] == "inference_basis"
    assert ChatService._apply_citation_assignments(
        reply, [item], missing,
        [{"index": 0, "kind": "direct_fact", "memory_ids": [8]}],
    ) is None


def test_source_link_can_point_to_a_reviewed_scope_inference():
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=8, content="记录时尚未完成"),
        evidence_role="answer",
        source_ref=SimpleNamespace(event_ids=[event_id]),
        source_events=[SimpleNamespace(
            event_id=event_id, content={"text": "当时还没有完成。"},
        )],
        source_spans=[SourceSpan(
            event_id, "text", 0, 9, "当时还没有完成。", "source_link",
        )],
    )
    reply = "之后是否完成，现有记录无法确认。"
    missing = ChatService._answer_citations(reply, [item])

    candidate, reason, annotations = ChatService._evaluate_citation_assignments(
        reply, [item], missing,
        [{"index": 0, "kind": "scope_inference", "memory_ids": [8]}],
    )

    assert reason == "applied"
    assert candidate == "之后是否完成，现有记录无法确认【M:8】。"
    reviewed = ChatService._annotate_citations(
        ChatService._answer_citations(candidate, [item]), annotations,
    )
    assert reviewed[0]["status"] == "inference_basis"
    assert reviewed[0]["citation_validity"] == "valid"
    assert ChatService._apply_citation_assignments(
        reply, [item], missing,
        [{"index": 0, "kind": "direct_fact", "memory_ids": [8]}],
    ) is None


@pytest.mark.asyncio
async def test_repair_timeout_is_visible_and_keeps_reply(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="目的地是苏州"),
        evidence_role="answer", source_events=[], source_spans=[],
    )

    class FakeCompletions:
        async def create(self, **kwargs):
            raise TimeoutError("simulated")

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply, usage, applied = await service._repair_missing_citations(
        "目的地是苏州。", [item],
    )
    assert (reply, usage, applied) == ("目的地是苏州。", None, False)
    assert service.citation_repair_diagnostic["status"] == "timeout"


@pytest.mark.asyncio
async def test_partial_evidence_reviews_question_coverage_even_when_cited(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="仓鼠叫芝麻"),
        evidence_role="partial", support_status="partial",
        source_events=[], source_spans=[],
    )
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=(
                    '{"coverage":{"status":"incomplete",'
                    '"missing_elements":["谁实施了取名动作"]},'
                    '"claim_checks":[{"index":0,"kind":"direct_fact","verdict":"partial","memory_ids":[7]}]}'
                )))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply, _usage, applied = await service._repair_missing_citations(
        "仓鼠叫芝麻【M:7】。", [item],
        question="核对我给仓鼠取名芝麻的来源。", answer_target="取名行为",
    )

    assert reply == "仓鼠叫芝麻【M:7】。"
    assert applied is False
    assert service.citation_repair_diagnostic["status"] == "coverage_reviewed"
    assert service.citation_repair_diagnostic["coverage_status"] == "incomplete"
    assert service.citation_repair_diagnostic["coverage_missing"] == ["谁实施了取名动作"]
    assert '"answer_target": "取名行为"' in captured["messages"][1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("quote_text", ["可见的关系句。", "隐藏的前句。", "伪造的话。", None])
async def test_review_reads_only_delivered_evidence_and_reports_claim_verdict(monkeypatch, quote_text):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    event_id = str(uuid4())
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7), evidence_role="answer",
        source_ref=SimpleNamespace(event_ids=[event_id]),
        source_events=[SimpleNamespace(
            event_id=event_id, content={"text": "隐藏的前句。可见的关系句。"},
        )],
        source_spans=[SourceSpan(event_id, "text", 6, 13, "可见的关系句。", "value")],
    )
    delivered = f"证据ID=7；L0 原始事件节选 {event_id}: …可见的关系句。"
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                    "coverage": {"status": "complete", "missing_elements": []},
                    "answer_scope": {"status": "focused", "unnecessary_segments": [], "reason": "只回答所问关系。"},
                    "claim_checks": [
                        {"index": 0, "kind": "direct_fact", "verdict": "supported", "memory_ids": [7],
                         "evidence_quotes": [{"memory_id": 7, "event_id": event_id, "quote": quote_text}] if quote_text else []},
                    ],
                })))], usage=None,
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: FakeClient())
    service = ChatService.__new__(ChatService)
    reply = "可见的关系句【M:7】。"
    reviewed, _usage, applied = await service._repair_missing_citations(
        reply, [item], question="核对关系句。", intent=QueryIntent.REVIEW,
        evidence_block=delivered,
        visible_l0_sources={event_id: ["…可见的关系句。"]},
    )

    payload = json.loads(captured["messages"][1]["content"])
    assert payload["evidence"] == delivered
    assert "隐藏的前句" not in captured["messages"][1]["content"]
    assert (reviewed, applied) == (reply, False)
    valid = quote_text == "可见的关系句。"
    assert service.citation_repair_diagnostic["coverage_status"] == ("complete" if valid else "uncertain")
    assert service._current_answer_citations(
        reply, [item], {event_id: ["…可见的关系句。"]},
    )[0]["claim_support_verdict"] == ("supported" if valid else "uncertain")
    assert bool(service.citation_repair_diagnostic["binding_errors"]) is not valid


@pytest.mark.asyncio
async def test_review_over_budget_keeps_original_without_provider_call(monkeypatch):
    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 1024)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1020)
    monkeypatch.setattr(
        ChatService, "_chat_provider",
        staticmethod(lambda: ("configured-chat", "https://example.invalid/v1", "test-key")),
    )
    monkeypatch.setattr(
        "mnemos.core.chat.service.AsyncOpenAI",
        lambda **_: pytest.fail("over-budget review must not call provider"),
    )
    item = SimpleNamespace(
        memory=SimpleNamespace(id=7, content="可见的关系句"),
        evidence_role="answer", source_events=[], source_spans=[],
    )
    service = ChatService.__new__(ChatService)
    reply = "可见的关系句【M:7】。"

    reviewed, usage, applied = await service._repair_missing_citations(
        reply, [item], question="核对关系句。", intent=QueryIntent.REVIEW,
        evidence_block="证据ID=7；可见的关系句。",
        visible_l0_sources={},
    )

    assert (reviewed, usage, applied) == (reply, None, False)
    assert service.citation_repair_diagnostic["status"] == "review_over_budget"
    assert (service.citation_repair_diagnostic["review_token_count"] >
            service.citation_repair_diagnostic["review_token_budget"])
