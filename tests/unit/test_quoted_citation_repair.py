"""Ground weak-summary citation repairs in actual delivered original quotes."""

import json
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    MemoryWithEvidence,
    SourceEvent,
    SourceReference,
    ValidPeriod,
)
from mnemos.core.retrieval.intent import QueryIntent


def case():
    now = datetime(2026, 4, 30, tzinfo=UTC)
    new, old = str(uuid4()), str(uuid4())
    memory = SimpleNamespace(id=7, content="我已经买到新的炖锅锅盖。",
                             structured_data={"subject": "我", "object": "炖锅锅盖", "value": "已买到新的"})
    item = MemoryWithEvidence(memory, .9, SourceReference([new, old], now), .9, ValidPeriod(now, None),
                              source_events=[SourceEvent(new, "message", {"role": "user", "text": "新锅盖已经买到，尺寸也合适。"}, now),
                                             SourceEvent(old, "message", {"role": "user", "text": "炖锅的锅盖裂了，我还没买新的。"}, now)],
                              evidence_role="answer", source_preview_required=True)
    item.source_spans = [EvidenceAssembler._source_span(memory, event) for event in item.source_events]
    assert all(span.match == "source_link" for span in item.source_spans)
    visible = ChatService._visible_l0_sources([item], QueryIntent.TASK)
    reply = f"买到了。新锅盖尺寸合适【L0:{new}】。"
    missing = [entry for entry in ChatService._answer_citations(reply, [item], visible) if entry["citation_validity"] == "missing"]
    assert len(missing) == 1
    checks = [{"index": 0, "claim": missing[0]["claim"], "verdict": "supported", "memory_ids": [7], "evidence_quotes": [
        {"memory_id": 7, "event_id": new, "quote": "新锅盖已经买到"},
        {"memory_id": 7, "event_id": old, "quote": "炖锅的锅盖裂了"},
    ]}]
    assignments = [{"index": 0, "kind": "direct_fact", "memory_ids": [7]}]
    return item, visible, reply, missing, checks, assignments


def test_quoted_originals_can_repair_a_composed_fact_without_upgrading_lexical_spans():
    item, visible, reply, missing, checks, assignments = case()
    originals = deepcopy([event.content for event in item.source_events])
    result, reason, annotations = ChatService._evaluate_citation_assignments(
        reply, [item], missing, assignments, visible, claim_review=checks,
    )
    assert reason == "applied" and result.startswith("买到了【M:7】。")
    citations = ChatService._annotate_citations(ChatService._answer_citations(result, [item], visible), annotations)
    assert not any(c["citation_validity"] == "missing" for c in citations)
    assert citations[0]["classification_basis"] == "model_review_with_verified_original_quotes"
    assert citations[0]["reviewed_evidence_quotes"] == checks[0]["evidence_quotes"]
    assert all(span.match == "source_link" for span in item.source_spans)
    assert [event.content for event in item.source_events] == originals


@pytest.mark.parametrize("role", ["bridge", "partial", "contradiction"])
def test_actual_reviewed_claim_support_is_not_decided_by_question_role(role):
    item, visible, reply, missing, checks, assignments = case()
    item.evidence_role = role
    result, reason, _ = ChatService._evaluate_citation_assignments(
        reply, [item], missing, assignments, visible, claim_review=checks)
    assert reason == "applied" and result.startswith("买到了【M:7】。")


@pytest.mark.parametrize("fault", [
    "no_review", "no_quotes", "partial", "uncertain", "unsupported", "other_claim",
    "fake_quote", "metadata_quote", "invisible", "outside_excerpt", "wrong_event", "not_attached",
    "not_linked", "wrong_memory", "uncovered_memory",
])
def test_a_supported_label_or_known_id_cannot_bypass_original_quote_guards(fault):
    item, visible, reply, missing, checks, assignments = case()
    if fault == "no_review":
        checks = []
    elif fault == "no_quotes":
        checks[0].pop("evidence_quotes")
    elif fault in {"partial", "uncertain", "unsupported"}:
        checks[0]["verdict"] = fault
    elif fault == "other_claim":
        checks[0]["claim"] = "还没买到。"
    elif fault == "fake_quote":
        checks[0]["evidence_quotes"][0]["quote"] = "新锅盖还没买到"
    elif fault == "metadata_quote":
        checks[0]["evidence_quotes"][0]["quote"] = "user"
    elif fault == "invisible":
        visible = {}
    elif fault == "outside_excerpt":
        visible[item.source_events[0].event_id] = ['{"text":"尺寸也合适。"}']
    elif fault == "wrong_event":
        eid = str(uuid4())
        checks[0]["evidence_quotes"][0]["event_id"] = eid
        visible[eid] = ['{"text":"新锅盖已经买到"}']
    elif fault == "not_attached":
        item.source_events = item.source_events[1:]
    elif fault == "not_linked":
        item.source_ref.event_ids = item.source_ref.event_ids[1:]
    elif fault == "wrong_memory":
        checks[0]["evidence_quotes"][0]["memory_id"] = 8
    elif fault == "uncovered_memory":
        second = deepcopy(item)
        second.memory.id = 8
        assignments[0]["memory_ids"] = checks[0]["memory_ids"] = [7, 8]
    elif fault == "bridge_only":
        item.evidence_role = "bridge"
    recalled = [item, second] if fault == "uncovered_memory" else [item]
    result, reason, _ = ChatService._evaluate_citation_assignments(
        reply, recalled, missing, assignments, visible, claim_review=checks,
    )
    assert result is None and reason in {"unsupported_role", "invalid_id"}


@pytest.mark.asyncio
@pytest.mark.parametrize("forged", [False, True])
async def test_one_review_response_is_validated_through_the_actual_repair_path(monkeypatch, forged):
    item, visible, reply, missing, checks, assignments = case()
    if forged:
        checks[0]["evidence_quotes"][0]["quote"] = "锅盖仍然没有买到"
    checks.append({"index": 1, "verdict": "supported", "memory_ids": [7]})
    calls = []

    class Completions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "claim_checks": [{**check, "kind": "direct_fact"} for check in checks],
                "coverage": {"status": "complete", "missing_elements": []},
            })))])

    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=Completions())))
    monkeypatch.setattr(ChatService, "_chat_provider", staticmethod(lambda: ("mock", "https://example.invalid/v1", "test-key")))
    service = ChatService.__new__(ChatService)
    final, _, applied = await service._repair_missing_citations(
        reply, [item], question="炖锅的新锅盖买到了吗？", intent=QueryIntent.TASK, visible_l0_sources=visible,
    )
    assert len(calls) == 1
    if forged:
        assert final == reply and not applied
        assert service.citation_repair_diagnostic["after_missing"] == 1
    else:
        assert final.startswith("买到了【M:7】。") and applied
        assert service.citation_repair_diagnostic["after_missing"] == 0
        citations = service._current_answer_citations(final, [item], visible)
        assert citations[0]["reviewed_evidence_quotes"] == checks[0]["evidence_quotes"]
