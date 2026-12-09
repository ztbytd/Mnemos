"""Regression protection for source transport, independent of model semantics."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.chat.service import ChatService, rejected_evidence_reply
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import TemporalFocus
from mnemos.core.source_handles import SourceHandles


def setup_case(rows=None, asynchronous=False, sources=True):
    ranked = [(NS(id=i, content="summary adds a word", source_event_ids=[f"uuid-{i}"]), .9)
              for i in (1, 2)]
    originals = {i: [{"event_id": f"uuid-{i}", "content": {"role": "user", "text": f"original {i}"}}]
                 for i in (1, 2)}
    data = {"decisions": rows if rows is not None else [decision(1)]}
    response = NS(choices=[NS(message=NS(content=json.dumps(data)))], usage=None)
    create = (AsyncMock if asynchronous else Mock)(return_value=response)
    client = NS(chat=NS(completions=NS(create=create)))
    selector = EvidenceSelector(**{"async_client" if asynchronous else "client": client})
    args = ("Which fact?", None, TemporalFocus.UNKNOWN, ranked, set())
    kwargs = {"source_events_by_candidate": originals} if sources else {}
    return selector, create, args, kwargs


def decision(mid, **kwargs):
    return {"memory_id": mid, "role": "answer", "needs": [f"fact {mid}"],
            "identity": "direct", "bridge_ids": [], "source_refs": [f"E{mid}"], **kwargs}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_program_binds_exact_original_and_single_role(asynchronous):
    selector, create, args, kwargs = setup_case(asynchronous=asynchronous)
    result, status = (await selector.select_async(*args, **kwargs) if asynchronous
                      else selector.select(*args, **kwargs))
    assert status == "selected" and [m.id for m, _ in result] == [1]
    assert create.call_count == 1
    assert selector.last_source_quotes == {1: {"uuid-1": ["original 1"]}}
    assert selector.last_selection_roles == {1: "answer"}
    assert selector.last_requirement_coverage == [{"need": "fact 1", "answer_ids": [1], "bridge_ids": []}]


@pytest.mark.parametrize("bad", [
    {"source_refs": ["E999"]}, {"source_refs": ["E2"]},
    {"identity": "unresolved", "bridge_ids": []},
    {"identity": "direct", "bridge_ids": [2]},
    {"role": "unsupported"}, {"verdict": "supported"},
])
def test_invalid_pointers_or_identity_never_upgrade_support(bad):
    selector, create, args, kwargs = setup_case([decision(1, **bad)])
    _, status = selector.select(*args, **kwargs)
    assert status == "failed" and create.call_count == 2
    attempts = selector.last_diagnostic["attempts"]
    assert len(attempts) == 2 and all(a["status"] == "rejected" and a["error"] for a in attempts)
    assert json.loads(attempts[0]["raw_response"])["decisions"][0] == decision(1, **bad)


def test_independent_valid_group_survives_but_full_answer_fast_path_does_not():
    selector, create, args, kwargs = setup_case([decision(1), decision(2, source_refs=["bad"])])
    selected, status = selector.select(*args, **kwargs)
    assert status == "partial" and [m.id for m, _ in selected] == [1]
    assert create.call_count == 2 and selector.last_answer_plan is None
    assert selector.last_diagnostic["coverage"] == "incomplete"
    assert selector.last_diagnostic["rejected_groups"][0]["memory_id"] == 2


@pytest.mark.parametrize("legacy_identity", [None, "context", "direct"])
def test_identity_structure_is_derived_from_external_dependencies(legacy_identity):
    row = decision(1)
    row.pop("identity")
    if legacy_identity is not None:
        row["identity"] = legacy_identity
    selector, create, args, kwargs = setup_case([row])
    # Retained older identity original is part of the same candidate, exactly
    # as in the real pot-lid/poster failures. It needs no external memory ID.
    kwargs["source_events_by_candidate"][1].append({
        "event_id": "uuid-old", "content": {"role": "user", "text": "older identity original"}})
    args[3][0][0].source_event_ids.append("uuid-old")
    row["source_refs"] = ["E1", "E2"]
    create.return_value.choices[0].message.content = json.dumps({"decisions": [row]})
    selected, status = selector.select(*args, **kwargs)
    assert status == "selected" and [m.id for m, _ in selected] == [1]
    assert create.call_count == 1
    assert selector.last_requirement_coverage[0]["bridge_ids"] == []
    assert set(selector.last_source_quotes[1]) == {"uuid-1", "uuid-old"}


def test_external_identity_source_without_its_bridge_is_rejected():
    selector, _, args, kwargs = setup_case([decision(1, source_refs=["E1", "E2"])])
    assert selector.select(*args, **kwargs)[1] == "failed"


def test_derived_context_still_requires_the_bridge_original():
    selector, _, args, kwargs = setup_case([
        decision(1, bridge_ids=[2], source_refs=["E1"]),
        {"memory_id": 2, "role": "bridge"}])
    assert selector.select(*args, **kwargs)[1] == "failed"


def test_bad_dependency_discards_its_dependent_fact():
    rows = [decision(1, identity="context", bridge_ids=[2], source_refs=["E1", "E2"]),
            decision(2, source_refs=["missing"])]
    selector, _, args, kwargs = setup_case(rows)
    assert selector.select(*args, **kwargs)[1] == "failed"


def test_same_original_handle_binds_to_explicit_bridge_without_inventing_identity():
    selector, _, args, kwargs = setup_case([
        decision(1, identity="context", bridge_ids=[2], source_refs=["E1", "E2"]),
        {"memory_id": 2, "role": "bridge"}])
    # The fact has retained the bridge's original too. E2 and E3 are the
    # exact same original linked to different candidates.
    kwargs["source_events_by_candidate"][1].append(kwargs["source_events_by_candidate"][2][0])
    args[3][0][0].source_event_ids.append("uuid-2")
    selected, status = selector.select(*args, **kwargs)
    assert status == "selected" and [m.id for m, _ in selected] == [1, 2]
    assert selector.last_source_quotes[2] == {"uuid-2": ["original 2"]}
    assert selector.last_requirement_coverage[0]["bridge_ids"] == [2]


def test_same_text_from_different_event_cannot_bind_a_missing_premise():
    catalog = SourceHandles()
    catalog.add(1, "uuid-a", "same text")
    catalog.add(2, "uuid-b", "same text")
    with pytest.raises(ValueError, match="not linked"):
        catalog.bind(["E1"], {2}, "source_refs")


def test_no_original_ablation_stays_no_original_but_can_acknowledge_unknown():
    selector, create, args, kwargs = setup_case([], sources=False)
    create.return_value.choices[0].message.content = json.dumps({
        "decisions": [], "answer_plan": {"basis": "recorded", "live_request_quote": None,
                                         "form": "unknown", "source_refs": [], "risks": []}})
    assert selector.select(*args, **kwargs) == ([], "selected")
    assert selector.last_answer_plan["form"] == "unknown"
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    assert payload["source_catalog"] == []
    assert all("source_events" not in row for row in payload["candidates"])


def test_review_handles_include_only_delivered_original_text():
    item = NS(memory=NS(id=1), source_ref=NS(event_ids=["uuid-1"]),
              source_events=[NS(event_id="uuid-1", content={"text": "visible original; hidden tail"})])
    visible = {"uuid-1": [json.dumps({"text": "visible original"})]}
    catalog = SourceHandles.for_review([item], visible)
    assert catalog.entries == {"E1": {"memory_id": 1, "event_id": "uuid-1", "quote": "visible original"}}
    row = {"index": 0, "claim": "claim", "verdict": "supported", "memory_ids": [1], "source_refs": ["E1"]}
    check = catalog.expand_review({"claim_checks": [row]})["claim_checks"][0]
    assert ChatService._quoted_original_support(0, "claim", [1], [item], [check], visible)
    changed = deepcopy(check)
    changed["verdict"] = "uncertain"
    assert not ChatService._quoted_original_support(0, "claim", [1], [item], [changed], visible)
    assert SourceHandles.for_review([item], {}).entries == {}
    with pytest.raises(ValueError, match="unknown source handle"):
        catalog.resolve(["uuid-1"], "source_refs")


def test_verification_failure_is_not_reported_as_absent_records():
    reply = rejected_evidence_reply({"status": "evidence_unavailable"})
    assert "核验未完成" in reply and "没有" not in reply


def test_budgeted_json_slice_keeps_only_exact_displayed_characters():
    item = NS(memory=NS(id=1), source_ref=NS(event_ids=["uuid"]),
              source_events=[NS(event_id="uuid", content={"text": 'hidden before; 他说"周六下午"; hidden after'})])
    catalog = SourceHandles.for_review([item], {"uuid": ['…他说\\"周六下午\\";…']})
    assert catalog.entries["E1"]["quote"] == '他说"周六下午";'


@pytest.mark.asyncio
async def test_review_wire_handles_bind_through_actual_repair(monkeypatch):
    from tests.unit.test_quoted_citation_repair import case
    from mnemos.config.settings import settings
    item, visible, reply, _, _, _ = case()
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        payload = json.loads(kwargs["messages"][1]["content"])
        refs = [r["source_ref"] for r in payload["source_catalog"]]
        data = {"coverage": {"status": "complete", "missing_elements": []},
                "answer_scope": {"status": "focused", "unnecessary_segments": [], "reason": "requested facts"},
                "claim_checks": [{"index": s["index"], "decision": "direct_supported",
                                  "source_refs": refs} for s in payload["segments"]]}
        return NS(choices=[NS(message=NS(content=json.dumps(data)))], usage=None)

    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(ChatService, "_chat_provider", staticmethod(lambda: ('mock', 'https://example.invalid', 'test')))
    monkeypatch.setattr('mnemos.core.chat.service.AsyncOpenAI', lambda **_: NS(chat=NS(completions=NS(create=create))))
    service = ChatService.__new__(ChatService)
    final, _, applied = await service._repair_missing_citations(reply, [item], question="炖锅的新锅盖买到了吗？",
                                                               visible_l0_sources=visible)
    assert applied and final.startswith("买到了【M:7】") and len(calls) == 1
    assert all(c["verdict"] == "supported" for c in service.citation_repair_diagnostic["claim_review"])


@pytest.mark.parametrize("decision,kind,verdict", [
    ("direct_supported", "direct_fact", "supported"),
    ("inference_supported", "scope_inference", "supported"),
    ("uncertain", "direct_fact", "uncertain"),
    ("unsupported", "unsupported", "unsupported"),
])
def test_single_review_decision_cannot_disagree_with_its_derived_verdict(decision, kind, verdict):
    catalog = SourceHandles()
    row = catalog.expand_review({"claim_checks": [{"index": 0, "decision": decision, "source_refs": []}]})["claim_checks"][0]
    assert (row["kind"], row["verdict"], row["memory_ids"]) == (kind, verdict, [])
    with pytest.raises(ValueError, match="derived decision fields"):
        catalog.expand_review({"claim_checks": [{"index": 0, "decision": decision, "verdict": "supported"}]})
