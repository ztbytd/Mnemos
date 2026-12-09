import json
from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from mnemos.config.settings import settings
from mnemos.core.ingestion import extractor as module
from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.core.references import PROVENANCE_KEY, provenance, unresolved_reference
from tests.semantic_fixtures import NOW, decision, event, extractor, memory, reviewed_payload


def test_clients_use_configured_timeout_and_retries(monkeypatch):
    sync, asynchronous = MagicMock(), MagicMock()
    monkeypatch.setattr(module, "OpenAI", sync)
    monkeypatch.setattr(module, "AsyncOpenAI", asynchronous)
    MemoryExtractor(api_key="offline-test")
    for factory in [sync, asynchronous]:
        assert factory.call_args.kwargs["timeout"] == settings.llm_timeout
        assert factory.call_args.kwargs["max_retries"] == settings.llm_max_retries


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "raw", ["新跑鞋试过了，尺码合适。", "这次儿童场先讲陶器。", "It fits.", "尺寸适合。"]
)
async def test_every_nonempty_draft_gets_one_semantic_review(asynchronous, raw):
    source = event(raw)
    item = ExtractedMemory(memory_type="fact", content=raw)
    service = extractor(
        {"memories": [item.model_dump()]}, reviewed_payload([item], [decision(source)])
    )
    result = await service.extract_async(source) if asynchronous else service.extract(source)
    assert result.tokens_used == 30
    assert provenance(result.memories[0])["source_event_id"] == str(source.event_id)
    call = (
        service.async_client.chat.completions.create
        if asynchronous
        else service.client.chat.completions.create
    )
    assert call.call_count == 2
    payload = json.loads(call.call_args.kwargs["messages"][1]["content"])
    assert payload["source_text"] == raw
    assert payload["source_message_time"] == str(NOW)
    assert result.semantic_review_notes[0]["draft_index"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_empty_draft_review_can_restore_a_fact(asynchronous):
    source = event("我把手册领回来了。")
    item = ExtractedMemory(memory_type="fact", content="手册已领回。")
    service = extractor({"memories": []}, reviewed_payload([item], [decision(source)], 0))
    result = await service.extract_async(source) if asynchronous else service.extract(source)
    assert len(result.memories) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_unresolved_identity_keeps_original_without_guess_or_replacement(asynchronous):
    source = event("这几个改成周末再浇。")
    raw = ExtractedMemory(
        memory_type="fact", content="香草改成周末浇水", structured_data={"subject": "香草"}
    )
    review = decision(source, identity="unresolved")
    service = extractor({"memories": [raw.model_dump()]}, reviewed_payload([raw], [review]))
    result = await service.extract_async(source) if asynchronous else service.extract(source)
    kept = result.memories[0]
    assert kept.content == source.content["text"]
    assert (
        kept.operation == "assert"
        and kept.target_memory_id is None
        and kept.context_memory_ids == []
    )
    assert set(kept.structured_data) == {PROVENANCE_KEY}
    assert unresolved_reference(kept)


@pytest.mark.parametrize(
    "fault",
    [
        "no_coverage",
        "duplicate_index",
        "bad_output_index",
        "empty_retained",
        "no_original_check",
        "no_decision",
        "hidden_quote",
    ],
)
def test_review_cannot_silently_drop_drafts_or_use_hidden_evidence(fault):
    source = event("新锅盖已经买到。")
    item = ExtractedMemory(memory_type="fact", content="新锅盖已经买到。")
    review = reviewed_payload([item], [decision(source)])
    sources = []
    context = []
    if fault == "no_coverage":
        review.pop("draft_coverage")
    if fault == "duplicate_index":
        review["draft_coverage"] *= 2
    if fault == "bad_output_index":
        review["draft_coverage"][0]["result_indices"] = [99]
    if fault == "empty_retained":
        review["memories"] = []
    if fault == "no_original_check":
        review.pop("original_checked")
    if fault == "no_decision":
        review["memories"][0].pop("semantic_decision")
    if fault == "hidden_quote":
        old_source = event("a" * 4000 + "hidden original", when=NOW - timedelta(days=1))
        old = memory(1, "identity", old_source)
        proof = decision(source, identity="context", premises=[(old, old_source)])
        proof.evidence[-1].quote = "hidden original"
        review = reviewed_payload([item.model_copy(update={"context_memory_ids": [1]})], [proof])
        sources, context = [old_source], [old]
    service = MemoryExtractor.__new__(MemoryExtractor)
    with pytest.raises(ValueError):
        service._finish_semantic_review(json.dumps(review), source, [item], context, sources, True)


@pytest.mark.parametrize("value", ["昨天", "2026-09-28", "bad-date"])
def test_parser_does_not_interpret_language_or_invent_timezone(value):
    items, notes = MemoryExtractor._parse_memories(
        {"memories": [{"memory_type": "event", "content": "活动已举行", "event_time_from": value}]}
    )
    assert items[0].event_time_from is None and len(notes) == 1


def test_model_review_corrects_frequency_and_anchors_source_date():
    source = event("昨天参加了例会，下次周三再去。")
    draft = ExtractedMemory(memory_type="event", content="每周三参加例会")
    corrected = ExtractedMemory(
        memory_type="event",
        content="9月28日参加例会，下次周三再去。",
        event_time_from=NOW - timedelta(days=1),
    )
    service = extractor(
        {"memories": [draft.model_dump()]}, reviewed_payload([corrected], [decision(source)])
    )
    result = service.extract(source)
    assert result.memories[0].content == corrected.content
    assert result.memories[0].event_time_from == NOW - timedelta(days=1)


def test_empty_review_requires_explicit_reason_for_removal():
    source = event("你好。")
    draft = ExtractedMemory(memory_type="fact", content="用户说你好")
    service = extractor({"memories": [draft.model_dump()]}, reviewed_payload([], []))
    result = service.extract(source)
    assert result.memories == [] and result.semantic_review_notes[0]["disposition"] == "not_memory"
