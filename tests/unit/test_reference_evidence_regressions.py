from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import TemporalFocus
from mnemos.core.retrieval.service import RecallService
from tests.semantic_fixtures import NOW, event, memory, response


def selection(answer=(), bridges=()):
    return {
        "answer_ids": list(answer),
        "bridge_ids": list(bridges),
        "partial_ids": [],
        "contradiction_ids": [],
        "requirements": [
            {"need": "requested fact", "answer_ids": list(answer), "bridge_ids": list(bridges)}
        ]
        if answer
        else [],
        "support_checks": [],
    }


def support_check(identifier, original, *, identity="direct", premises=()):
    return {
        "memory_id": identifier,
        "verdict": "supported",
        "identity": identity,
        "bridge_ids": [old.id for old, _ in premises],
        "evidence_quotes": [
            {
                "memory_id": identifier,
                "event_id": str(original.event_id),
                "quote": original.content["text"],
            },
            *[
                {
                    "memory_id": old.id,
                    "event_id": str(source.event_id),
                    "quote": source.content["text"],
                }
                for old, source in premises
            ],
        ],
    }


def sources(*pairs):
    return {
        old.id: [{"event_id": str(source.event_id), "content": source.content, "is_excerpt": False}]
        for old, source in pairs
    }


@pytest.mark.parametrize(
    "raw,summary",
    [
        ("这次儿童场先讲陶器。", "儿童场讲解先介绍陶器"),
        ("新跑鞋尺码合适。", "用户的新跑鞋尺寸适合"),
        ("The new trainers fit.", "My running shoes fit well."),
    ],
)
def test_selector_accepts_reviewed_support_without_string_identity(raw, summary):
    original = event(raw)
    old = memory(1, summary, original)
    output = selection((1,))
    output["support_checks"] = [support_check(1, original)]
    EvidenceSelector._validate_identity_coverage(
        response(output), [(old, 1)], [(old, 1)], set(), True, sources((old, original))
    )


@pytest.mark.parametrize(
    "fault",
    [
        "absent_review",
        "absent_quote",
        "invented_quote",
        "wrong_source",
        "missing_original",
        "excerpt",
        "hidden_premise",
        "missing_requirement",
        "context_as_answer",
        "bad_verdict",
        "unresolved",
        "duplicate_check",
    ],
)
def test_selector_rejects_invalid_structural_support(fault):
    original = event("新锅盖尺寸合适。")
    premise_source = event("炖锅的锅盖裂了，还没买新的。", when=NOW - timedelta(days=1))
    answer = memory(2, "炖锅新锅盖尺寸合适", original)
    premise = memory(1, "炖锅的锅盖", premise_source)
    ranked = [(answer, 0.9), (premise, 0.8)]
    output = selection((2,), (1,))
    output["support_checks"] = [
        support_check(2, original, identity="context", premises=[(premise, premise_source)])
    ]
    raw = sources((answer, original), (premise, premise_source))
    context_only = set()
    if fault == "absent_review":
        output.pop("support_checks")
    if fault == "absent_quote":
        output["support_checks"][0]["evidence_quotes"] = []
    if fault == "invented_quote":
        output["support_checks"][0]["evidence_quotes"][0]["quote"] = "未提供的原文"
    if fault == "wrong_source":
        output["support_checks"][0]["evidence_quotes"][0]["event_id"] = str(premise_source.event_id)
    if fault == "missing_original":
        raw.pop(2)
    if fault == "excerpt":
        raw[1][0]["is_excerpt"] = True
    if fault == "hidden_premise":
        output["bridge_ids"] = []
    if fault == "missing_requirement":
        output["requirements"] = []
    if fault == "context_as_answer":
        context_only = {2}
    if fault == "bad_verdict":
        output["support_checks"][0]["verdict"] = "partial"
    if fault == "unresolved":
        output["support_checks"][0]["identity"] = "unresolved"
    if fault == "duplicate_check":
        output["support_checks"] *= 2
    with pytest.raises(ValueError):
        EvidenceSelector._validate_identity_coverage(
            response(output), ranked, ranked, context_only, True, raw
        )


def test_unrelated_context_truncation_does_not_override_semantic_premise_decision():
    original = event("新锅盖已经买到。")
    older = event("炖锅还未买新锅盖。", when=NOW - timedelta(days=1))
    answer, premise = memory(2, "炖锅新锅盖已经买到", original), memory(1, "炖锅锅盖", older)
    output = selection((2,), (1,))
    output["support_checks"] = [
        support_check(2, original, identity="context", premises=[(premise, older)])
    ]
    ranked = [(answer, 0.9), (premise, 0.8)]
    EvidenceSelector._validate_identity_coverage(
        response(output), ranked, ranked, {1}, False, sources((answer, original), (premise, older))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,status,verdict",
    [
        ("partial_ids", "partial", "partial"),
        ("contradiction_ids", "contradicted", "contradicted"),
    ],
)
@pytest.mark.parametrize("async_call", [False, True])
async def test_noncomplete_evidence_preserves_reviewed_identity_premises(
    role,
    status,
    verdict,
    async_call,
):
    original = event("新盖没有到货。")
    older = event("炖锅要换锅盖。", when=NOW - timedelta(days=1))
    fact, premise = memory(2, "炖锅新盖没有到货", original), memory(1, "炖锅锅盖", older)
    output = selection(bridges=(1,))
    output[role] = [2]
    check = support_check(2, original, identity="context", premises=[(premise, older)])
    check["verdict"] = verdict
    output["support_checks"] = [check]
    create = (
        AsyncMock(return_value=response(output))
        if async_call
        else Mock(return_value=response(output))
    )
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(**{"async_client" if async_call else "client": provider})
    args = ("炖锅新盖到货了吗？", None, TemporalFocus.CURRENT, [(fact, 1), (premise, 0.5)], set())
    kwargs = {
        "source_events_by_candidate": sources((fact, original), (premise, older)),
        "context_only_ids": {1},
    }
    selected, result = (
        await selector.select_async(*args, **kwargs)
        if async_call
        else selector.select(*args, **kwargs)
    )
    assert result == status and [old.id for old, _ in selected] == [2, 1]
    assert selector.last_source_quotes[1][str(older.event_id)] == [older.content["text"]]
    assert selector.last_source_quotes[2][str(original.event_id)] == [original.content["text"]]
    assert selector.last_selection_roles == {
        2: "partial" if role == "partial_ids" else "contradiction",
        1: "bridge",
    }


def test_history_pool_uses_metadata_not_words_and_exposes_actual_truncation():
    source = event("irrelevant wording")
    current = memory(20, "它已经更改", source, fact_time_scope="current")
    history = [
        memory(i, f"arbitrary text {i}", source, fact_time_scope="past") for i in range(1, 7)
    ]
    ranked = [(current, 1), *[(old, 0.5) for old in history]]
    pool, contexts, complete = RecallService._reference_context_candidates(
        ranked, [(current, 1)], TemporalFocus.CURRENT, ("any name",), 10, NOW
    )
    assert current in [old for old, _ in pool]
    assert len(contexts) == 4 and not complete
    assert len(pool) <= 10


def test_truncated_current_candidates_are_not_relabelled_as_history():
    source = event("source")
    ranked = [(memory(i, "current", source, fact_time_scope="current"), 0.9) for i in range(12)]
    pool, contexts, complete = RecallService._reference_context_candidates(
        ranked, ranked, TemporalFocus.CURRENT, (), 10, NOW
    )
    assert len(pool) == 10 and not contexts and not complete


def test_future_history_is_not_supplied_as_a_premise():
    source = event("source")
    current = memory(1, "current", source, fact_time_scope="current")
    future = memory(
        2, "future", source, fact_time_scope="past", event_time_from=NOW + timedelta(days=1)
    )
    pool, contexts, _ = RecallService._reference_context_candidates(
        [(current, 1), (future, 0.8)], [(current, 1)], TemporalFocus.CURRENT, (), 10, NOW
    )
    assert contexts == set() and pool == [(current, 1)]
