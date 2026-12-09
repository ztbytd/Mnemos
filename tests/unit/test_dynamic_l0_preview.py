"""Selected L0 sources are budgeted as a complete, relation-preserving group."""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler, SourceEvent, SourceSpan, render_evidence_context,
    source_event_excerpt,
)
from mnemos.core.retrieval.intent import QueryIntent
from mnemos.core.retrieval.service import RecallService


NOW = datetime(2026, 9, 26, tzinfo=UTC)


def _item(index: int, original: str, quote: str):
    event_id = str(uuid4())
    event = SourceEvent(
        event_id, "message", {"role": "user", "text": original}, NOW,
    )
    position = original.index(quote)
    return SimpleNamespace(
        memory=SimpleNamespace(
            id=index, memory_type="fact", content=f"第 {index} 条事实",
            valid_to=None, fact_time_scope="unknown", assertion_status=None,
        ),
        source_ref=SimpleNamespace(event_ids=[event_id]),
        source_events=[event],
        source_spans=[SourceSpan(
            event_id, "text", position, position + len(quote), quote, "value",
        )],
        evidence_role="answer", support_status="selected",
        source_preview_chars_by_event={},
        source_preview_chars=None,
    )


def test_review_includes_more_than_eight_selected_originals():
    items = [_item(i, f"第 {i} 条原文。", f"第 {i} 条原文") for i in range(1, 10)]
    prompt, preview = ChatService.__new__(ChatService)._build_system_prompt(
        items, intent=QueryIntent.REVIEW,
    )

    assert preview.count("L0 原始事件") == 9
    assert items[-1].source_events[0].event_id in prompt


def test_history_includes_all_three_selected_versions():
    items = [_item(i, f"第 {i} 版负责人是甲。", f"第 {i} 版负责人") for i in range(1, 4)]
    prompt, preview = ChatService.__new__(ChatService)._build_system_prompt(
        items, intent=QueryIntent.HISTORY,
    )

    assert preview.count("L0 原始事件") == 3
    assert all(item.source_events[0].event_id in prompt for item in items)


def test_budget_shrinks_context_but_keeps_whole_relation_sentence():
    relation = "负责人原来是姜宛，现在改由陆晴负责。"
    item = _item(1, "前" * 900 + "。" + relation + "后" * 900, "改由陆晴负责")
    service = RecallService.__new__(RecallService)
    full = service._count_evidence_tokens([item], include_l0=True).tokens
    # The exact minimum is applied by _fit_selected_evidence, then counted.
    item.source_preview_chars_by_event[item.source_events[0].event_id] = len(relation)
    minimum = service._count_evidence_tokens([item], include_l0=True).tokens
    item.source_preview_chars_by_event = {}
    budget = (full + minimum) // 2

    selected, compressed = service._fit_selected_evidence([item], budget, True)
    excerpt, shortened = source_event_excerpt(
        item, item.source_events[0],
        item.source_preview_chars_by_event[item.source_events[0].event_id],
    )

    assert selected == [item]
    assert compressed and shortened
    assert relation in excerpt
    assert excerpt.count("前") < 900
    assert service._count_evidence_tokens(selected, include_l0=True).tokens <= budget


def test_budget_below_complete_relation_rejects_entire_bundle():
    relation = "负责人原来是姜宛，现在改由陆晴负责。"
    items = [_item(i, "前" * 900 + "。" + relation + "后" * 900, "改由陆晴负责")
             for i in range(1, 4)]
    service = RecallService.__new__(RecallService)
    service._fit_selected_evidence(items, 1, True)
    minimum = service._count_evidence_tokens(items, include_l0=True).tokens

    selected, _compressed = service._fit_selected_evidence(items, minimum - 1, True)
    assert selected == []
    assert len(items) == 3


def test_budget_counts_exact_rendered_evidence_and_marks_missing_source():
    item = _item(1, "原始事件说明负责人已变更。", "负责人已变更")
    missing_id = str(uuid4())
    item.source_ref.event_ids.append(missing_id)
    preview = render_evidence_context([item], include_l0=True)
    service = RecallService.__new__(RecallService)

    assert missing_id in preview
    assert "未读取到" in preview
    counted = service._count_evidence_tokens([item], include_l0=True).tokens
    assert counted == service._token_counter.count(preview).tokens


def test_normalized_date_locates_late_source_sentence():
    relation = "最终决定：甲项目的交付日期改为十一月八日。"
    original = "会议背景：讨论材料与排期。" * 55 + relation
    event = SourceEvent(str(uuid4()), "message", {"role": "user", "text": original}, NOW)
    memory = SimpleNamespace(
        content="甲项目的交付日期改为2026年11月8日。",
        structured_data={"value": "2026-11-08"},
    )

    span = EvidenceAssembler._source_span(memory, event)
    assert span is not None
    assert span.match == "lexical_overlap"
    assert span.quote == relation
    assert original[span.start:span.end] == relation

    excerpt, shortened = source_event_excerpt(
        SimpleNamespace(source_spans=[span]), event, 120,
    )
    assert shortened and relation in excerpt


def test_budget_preserves_model_reviewed_premise_instead_of_similar_summary_span():
    premise = "潮汐是海岸咖啡项目的代号。"
    original = "无关背景是思源黑体。" + "背景。" * 150 + premise + "结尾。" * 150
    item = _item(1, original, "思源黑体")
    source = item.source_events[0]
    item.reviewed_source_quotes = {source.event_id: [premise]}
    excerpt, shortened = source_event_excerpt(item, source, 80)
    assert shortened and premise in excerpt
    assert "思源黑体" not in excerpt


def test_unlocated_reviewed_premise_does_not_fall_back_to_a_different_lexical_span():
    item = _item(1, "前文。" * 80 + "已提供的事实。", "已提供的事实")
    source = item.source_events[0]
    item.reviewed_source_quotes = {source.event_id: ["未出现在实际原文中的前提"]}
    excerpt, shortened = source_event_excerpt(item, source, 40)
    assert not shortened and "前文。" * 80 in excerpt
