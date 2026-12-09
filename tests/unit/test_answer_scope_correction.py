"""Scope correction must preserve evidence, necessary unknowns, and bounded calls."""
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService


def scope(status="focused"):
    return {"status": status, "unnecessary_segments": [1] if status == "unnecessary_uncertainty" else [],
            "reason": "The question asks completion, not continued possession."}


def diagnostic(status="focused", verdict="supported", quote="包裹已签收。"):
    return {"answer_scope": scope(status), "coverage_status": "complete", "after_missing": 0,
            "under_cited_after": 0, "claim_review": [{"index": 0, "kind": "direct_fact",
                "claim": "已签收。", "verdict": verdict, "memory_ids": [7],
                "evidence_quotes": [{"memory_id": 7, "event_id": "evt", "quote": quote}]}]}


def prepare(monkeypatch, second=None, failure=None):
    service = ChatService.__new__(ChatService)
    service.citation_review_annotations = []
    memory = NS(memory=NS(id=7), source_ref=NS(event_ids=["evt"]),
                source_events=[NS(event_id="evt", content={"text": "包裹已签收。"})])
    reviews = []
    async def review(answer, recalled, **kwargs):
        reviews.append((answer, kwargs))
        service.citation_repair_diagnostic = diagnostic("unnecessary_uncertainty") if len(reviews) == 1 else second or diagnostic()
        service.citation_review_annotations = [len(reviews)]
        return answer, {"prompt": 2, "completion": 3}, False
    service._review_answer_citations = review
    service._current_answer_citations = lambda *args: [{"citation_validity": "valid"}]
    create = AsyncMock(side_effect=failure, return_value=NS(usage=NS(prompt_tokens=5, completion_tokens=7),
                     choices=[NS(message=NS(content="已签收。【M:7】"))]))
    class Client:
        chat = NS(completions=NS(create=create))
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **kwargs: Client())
    monkeypatch.setattr(service, "_chat_provider", lambda: ("mock", "https://example.invalid", "test"))
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    kwargs = {"question": "包裹签收了吗？", "evidence_block": "包裹已签收。",
              "visible_l0_sources": {"evt": ["包裹已签收。"]}}
    return service, [memory], kwargs, reviews, create


@pytest.mark.asyncio
async def test_one_rewrite_and_recheck_with_same_evidence(monkeypatch):
    service, memories, kwargs, reviews, create = prepare(monkeypatch)
    answer, usage, applied = await service._repair_missing_citations("已签收，但是否仍持有未知。", memories, **kwargs)
    assert answer == "已签收。【M:7】" and applied
    assert len(reviews) == 2 and create.await_count == 1
    assert reviews[0][1] == reviews[1][1] == kwargs
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    assert payload["evidence"] == kwargs["evidence_block"]
    assert usage == {"prompt": 9, "completion": 13}
    assert service.citation_repair_diagnostic["scope_correction"]["status"] == "accepted"
    json.dumps(service.citation_repair_diagnostic)  # no recursive diagnostic graph


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [diagnostic("unnecessary_uncertainty"), diagnostic("uncertain"),
    diagnostic(verdict="unsupported"), diagnostic(quote="invented source"),
    {**diagnostic(), "coverage_status": "incomplete"}, {**diagnostic(), "after_missing": 1},
    {**diagnostic(), "answer_scope": {"status": "not_checked"}}])
async def test_bad_rewrite_is_rejected_without_second_rewrite(monkeypatch, second):
    service, memories, kwargs, reviews, create = prepare(monkeypatch, second=second)
    original = "已签收，但是否仍持有未知。"
    answer, _, applied = await service._repair_missing_citations(original, memories, **kwargs)
    assert answer == original and not applied and create.await_count == 1 and len(reviews) == 2
    assert service.citation_review_annotations == [1]
    assert service.citation_repair_diagnostic["scope_correction"]["status"] == "rejected"


@pytest.mark.asyncio
async def test_transport_failure_preserves_original(monkeypatch):
    service, memories, kwargs, reviews, create = prepare(monkeypatch, failure=TimeoutError())
    answer, _, _ = await service._repair_missing_citations("original", memories, **kwargs)
    assert answer == "original" and len(reviews) == 1 and create.await_count == 1
    assert service.citation_repair_diagnostic["scope_correction"]["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["focused", "uncertain", "not_checked"])
async def test_necessary_or_unverified_unknowns_are_not_rewritten(monkeypatch, status):
    service, memories, kwargs, _, create = prepare(monkeypatch)
    async def review(answer, recalled, **kwargs):
        service.citation_repair_diagnostic = {"answer_scope": {"status": status}}
        return answer, None, False
    service._review_answer_citations = review
    answer, _, _ = await service._repair_missing_citations("已签收，但现在的位置不知道。", memories,
        **{**kwargs, "question": "签收了吗，现在放哪里？"})
    assert answer == "已签收，但现在的位置不知道。"
    create.assert_not_called()


@pytest.mark.asyncio
async def test_no_evidence_or_budget_does_not_call_rewriter(monkeypatch):
    service, memories, kwargs, _, create = prepare(monkeypatch)
    answer, _, _ = await service._repair_missing_citations("original", memories, **{**kwargs, "evidence_block": None})
    assert answer == "original"
    assert service.citation_repair_diagnostic["scope_correction"]["status"] == "evidence_unavailable"
    service, memories, kwargs, _, create = prepare(monkeypatch)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 1025)
    await service._repair_missing_citations("original", memories, **kwargs)
    assert service.citation_repair_diagnostic["scope_correction"]["status"] == "over_budget"
    create.assert_not_called()


@pytest.mark.parametrize("invalid", [
    None,
    {**scope(), "unnecessary_segments": [0]},
    {**scope("unnecessary_uncertainty"), "unnecessary_segments": [9]},
    {**scope("unnecessary_uncertainty"), "unnecessary_segments": [True]},
    {**scope("unnecessary_uncertainty"), "unnecessary_segments": [0, 0]},
    {**scope(), "reason": ""},
])
def test_invalid_scope_never_authorizes_a_rewrite(invalid):
    errors = ChatService._citation_review_contract_errors(
        {"answer_scope": invalid, "claim_checks": []}, missing_count=0, claim_count=0,
        valid_ids=set(), needs_coverage=False)
    assert any(e["path"].startswith("answer_scope") for e in errors)
