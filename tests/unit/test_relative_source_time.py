"""Preserve both time anchors in review; mocks do not prove semantic grading."""

import json
from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.service import SOURCE_RELATIVE_TIME_RULES, ChatService
from mnemos.core.retrieval.evidence import (
    MemoryWithEvidence,
    SourceEvent,
    SourceReference,
    SourceSpan,
    ValidPeriod,
)
from mnemos.core.retrieval.intent import QueryIntent


@pytest.mark.asyncio
@pytest.mark.parametrize("query_time,verdict", [
    ("2026-03-31T09:00:00+08:00", "partial"),
    ("2026-03-29T09:00:00+08:00", "supported"),
    (None, "uncertain"),
])
async def test_single_cited_relative_date_gets_both_anchors_without_changing_sources(monkeypatch, query_time, verdict):
    source_time = datetime.fromisoformat("2026-03-29T10:06:00+08:00")
    event_id = str(uuid4())
    original = "新跑鞋昨天试过了，尺码合适，周末可以穿。"
    memory = SimpleNamespace(id=7, memory_type="fact", content="新跑鞋昨天试过，尺码合适。", valid_to=None,
                             fact_time_scope="past", structured_data={"subject": "新跑鞋", "value": "尺码合适"})
    item = MemoryWithEvidence(
        memory, .9, SourceReference([event_id], source_time), .9, ValidPeriod(source_time, None),
        source_events=[SourceEvent(event_id, "message", {"role": "user", "text": original}, source_time)],
        source_spans=[SourceSpan(event_id, "text", 0, len(original), original, "memory_content")],
        evidence_role="answer", source_preview_required=True,
    )
    captured = []
    reply = "你昨天试穿过新跑鞋，尺码合适【M:7】。"

    class Completions:
        async def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "coverage": {"status": "complete" if verdict == "supported" else "uncertain", "missing_elements": []},
                "answer_scope": {"status": "focused", "unnecessary_segments": [], "reason": "Answers the fitting question."},
                "claim_checks": [{"index": 0, "kind": "direct_fact", "verdict": verdict, "memory_ids": [7], "source_quote": original,
                                  "evidence_quotes": [{"memory_id": 7, "event_id": event_id, "quote": original}]}],
            })))])

    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=Completions())))
    monkeypatch.setattr(ChatService, "_chat_provider", staticmethod(lambda: ("mock", "https://example.invalid/v1", "test-key")))
    service = ChatService.__new__(ChatService)
    prompt, evidence = service._build_system_prompt([item], intent=QueryIntent.TASK)
    result, _, applied = await service._repair_missing_citations(
        reply, [item], question="新跑鞋试穿得怎么样？", intent=QueryIntent.TASK,
        evidence_block=evidence, as_of=datetime.fromisoformat(query_time) if query_time else None,
        visible_l0_sources={event_id: [json.dumps(item.source_events[0].content, ensure_ascii=False)]},
    )
    assert len(captured) == 1  # One source and a valid marker still need time review.
    messages = captured[0]["messages"]
    payload = json.loads(messages[1]["content"])
    assert payload["answer_reference_time"] == query_time
    assert source_time.isoformat() in payload["evidence"] and original in payload["evidence"]
    assert payload["segments"][0]["text"] == "你昨天试穿过新跑鞋，尺码合适。"
    assert payload["segments"][0]["needs_citation"] is False
    assert SOURCE_RELATIVE_TIME_RULES in messages[0]["content"] and SOURCE_RELATIVE_TIME_RULES in prompt
    assert service.citation_repair_diagnostic["claim_review"][0]["verdict"] == verdict
    assert result == reply and not applied  # Review is diagnostic; it does not rewrite source facts.
    assert item.source_events[0].content["text"] == original and item.source_events[0].created_at == source_time
