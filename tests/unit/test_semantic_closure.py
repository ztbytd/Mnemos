"""Adverse model outputs, finite recovery, and source preservation across stages."""
import copy
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.references import seal_decision, validate_decision
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import IntentClassifier, MemoryNeed, TemporalFocus
from mnemos.core.retrieval.router import IntentRouter
from mnemos.utils.model_usage import collect_model_usage
from tests.semantic_fixtures import NOW, IndexedAsyncMock, IndexedMock, decision, event, memory, response, reviewed_payload
from tests.unit.test_reference_evidence_regressions import selection, sources, support_check


@pytest.mark.parametrize("target,clues", [
    ("this occasion's chosen seasoning", ["meal"]),
    ("设备交付进展", ["机组"]),
    ("今回の置き場所", ["書類"]),
])
def test_concrete_lookup_fields_cannot_be_overridden_by_none(target, clues):
    interpretation = IntentClassifier._parse_detailed(response({
        "intent":"chat", "confidence":.98, "memory_need":"none",
        "answer_target":target, "lookup_clues":clues,
    }))
    assert interpretation.memory_need == MemoryNeed.PROBE
    assert IntentRouter().route(interpretation.intent, memory_need=interpretation.memory_need).retrieve_memory


@pytest.mark.parametrize("payload", [
    {"answer_target":None, "lookup_clues":[]},
    {"answer_target":None, "lookup_clues":["topic"]},
    {"answer_target":"editing target", "lookup_clues":[]},
])
def test_nonlookup_requests_keep_their_no_memory_route(payload):
    interpretation = IntentClassifier._parse_detailed(response({
        "intent":"chat", "confidence":.9, "memory_need":"none", **payload,
    }))
    assert interpretation.memory_need == MemoryNeed.NONE
    assert not IntentRouter().route(interpretation.intent, memory_need=interpretation.memory_need).retrieve_memory


@pytest.mark.parametrize("role", ["replacement", "identity", "time"])
def test_every_actually_reviewed_source_is_retained_but_unused_ancestors_are_not(role):
    older = event("Equipment D's packaging awaits confirmation.", when=NOW-timedelta(days=1))
    unused = event("An independent purchasing limit.", when=NOW-timedelta(days=2))
    old = memory(71, "Equipment D's packaging awaits confirmation.", older,
                 source_event_ids=[older.event_id, unused.event_id])
    new = event("The packaging has been collected.")
    item = ExtractedMemory(memory_type="fact", content="Equipment D's packaging was collected.",
                           operation="replace", target_memory_id=71)
    proof = decision(new, target=(old, older))
    if role == "identity":
        proof.evidence[-1].role = "identity"
        proof.evidence.append(copy.deepcopy(decision(new, target=(old, older)).evidence[-1]))
        proof.identity = "context"
        item.context_memory_ids = [71]
    elif role == "time":
        proof.evidence.append(copy.deepcopy(proof.evidence[-1]))
        proof.evidence[-1].role = "time"
    seal_decision(item, proof, new.event_id)
    validate_decision(item, new, [old], [older, unused])
    assert MemoryPersistenceService._source_ids(item, new.event_id, {71:old}) == [new.event_id, older.event_id]


def extractor_with_responses(payloads):
    extractor = MemoryExtractor.__new__(MemoryExtractor)
    extractor.model = "offline"
    extractor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=IndexedMock(side_effect=[response(v) for v in payloads]))))
    extractor.async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=IndexedAsyncMock(side_effect=[response(v) for v in payloads]))))
    return extractor


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("repair_valid", [False, True])
async def test_invented_original_quote_gets_one_repair_without_rerunning_the_draft(asynchronous, repair_valid):
    new = event("The opening time was changed to half past six.")
    item = ExtractedMemory(memory_type="event", content="Opening time changed to half past six.")
    good = reviewed_payload([item], [decision(new)])
    bad = copy.deepcopy(good)
    bad["memories"][0]["semantic_decision"]["evidence"][0]["quote"] = "A fabricated rewritten quote."
    extractor = extractor_with_responses([{"memories":[item.model_dump()]}, bad, good if repair_valid else bad])
    call = extractor.async_client.chat.completions.create if asynchronous else extractor.client.chat.completions.create
    with collect_model_usage() as usage:
        if repair_valid:
            result = await extractor.extract_async(new) if asynchronous else extractor.extract(new)
            assert result.semantic_review_attempts == 2
            assert result.tokens_used == 45
            validate_decision(result.memories[0], new, [], [])
        else:
            with pytest.raises(ValueError):
                if asynchronous:
                    await extractor.extract_async(new)
                else:
                    extractor.extract(new)
    assert call.call_count == 3
    assert usage.by_kind["extraction"].calls == 1
    assert usage.by_kind["extraction_review"].calls == 2
    assert json.loads(call.call_args.kwargs["messages"][-1]["content"])["contract_error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("repair_mode", ["bridge", "still_invalid", "direct_explained"])
async def test_conflicting_identity_decisions_require_explicit_bounded_reconsideration(asynchronous, repair_mode):
    older = event("The equipment in room Z used the former schedule.", when=NOW-timedelta(days=1))
    new = event("Room Z equipment now follows the revised schedule."
                if repair_mode == "direct_explained" else
                "These now follow the revised schedule instead.")
    old = memory(71, older.content["text"], older, fact_time_scope="past")
    item = ExtractedMemory(memory_type="fact", content=new.content["text"])
    seal_decision(item, decision(new, identity="unresolved"), new.event_id)
    fact = memory(83, new.content["text"], new, structured_data=item.structured_data)
    ranked = [(fact,1), (old,.5)]
    initial = selection((83,))
    initial["support_checks"] = [support_check(83, new)]
    fixed = selection((83,), (71,))
    fixed["support_checks"] = [support_check(83, new, identity="context", premises=[(old,older)])]
    if repair_mode == "still_invalid":
        fixed = initial
    if repair_mode == "direct_explained":
        fixed = copy.deepcopy(initial)
        fixed["support_checks"][0].update(identity_reviewed=True,
                                          identity_explanation="Synthetic deliberate source-only reconsideration.")
    create = AsyncMock(side_effect=[response(initial), response(fixed)]) if asynchronous else Mock(side_effect=[response(initial),response(fixed)])
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(**{"async_client" if asynchronous else "client":provider})
    args = ("What schedule applies to room Z's equipment?", None, TemporalFocus.CURRENT, ranked, set())
    kwargs = {"source_events_by_candidate":sources((fact,new),(old,older)), "context_only_ids":{71}}
    selected, status = await selector.select_async(*args,**kwargs) if asynchronous else selector.select(*args,**kwargs)
    assert create.call_count == selector.last_review_attempts == 2
    if repair_mode == "bridge":
        assert status == "selected"
        assert [m.id for m,_ in selected] == [83,71]
        assert selector.last_source_quotes[71][str(older.event_id)] == [older.content["text"]]
    elif repair_mode == "still_invalid":
        assert status == "failed"
        assert selector.last_selection_roles == {}
    else:
        assert status == "selected"
        assert [m.id for m,_ in selected] == [83]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_bad_selector_source_is_not_accepted_after_retry(asynchronous):
    new = event("The item was delivered.")
    fact = memory(83, "The item was delivered", new)
    invalid = selection((83,))
    invalid["support_checks"] = [support_check(83,new)]
    invalid["support_checks"][0]["evidence_quotes"][0]["quote"] = "Never present in the original"
    create = AsyncMock(return_value=response(invalid)) if asynchronous else Mock(return_value=response(invalid))
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(**{"async_client" if asynchronous else "client":provider})
    args = ("Has the item arrived?", None, TemporalFocus.UNKNOWN, [(fact,1)],set())
    kwargs = {"source_events_by_candidate":sources((fact,new))}
    _,status = await selector.select_async(*args,**kwargs) if asynchronous else selector.select(*args,**kwargs)
    assert status == "failed" and create.call_count == 2
    assert selector.last_source_quotes == {}
