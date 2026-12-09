"""Wire choices, exact hydration, and the archived u05 failure (no live model)."""

import copy
import asyncio
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.ingestion.review_sources import EvidenceIntegrityError, build_review_sources, hydrate_review
from mnemos.core.references import provenance, validate_decision
from mnemos.utils.model_usage import collect_model_usage
from tests.semantic_fixtures import NOW, decision, event, memory, response, reviewed_payload
from tests.unit.test_recorded_semantic_contracts import recorded_inputs

RECORD = json.loads((Path(__file__).parents[1] / 'fixtures/recorded_u05_source_index_failure.json').read_text(encoding='utf-8'))


def inputs():
    old_source = event('The old schedule is preliminary.', when=NOW-timedelta(days=1))
    other_source = event('The independent constraint remains.', when=NOW-timedelta(days=2))
    old = memory(71, old_source.content['text'], old_source)
    other = memory(72, other_source.content['text'], other_source)
    source = event('The schedule changed.')
    context, originals = [old, other], [old_source, other_source]
    catalogue = build_review_sources(source, context, originals)
    item = ExtractedMemory(memory_type='fact', content=source.content['text'], operation='replace', target_memory_id=71)
    internal = reviewed_payload([item], [decision(source, target=(old, old_source))], context=context, originals=originals)
    wire = copy.deepcopy(internal)
    wire['memories'][0]['semantic_decision']['evidence'] = [
        {'source_index': 0, 'role': 'fact'},
        {'source_index': catalogue.indices(71)[0], 'role': 'replacement'},
    ]
    for row in wire['state_review']:
        row['evidence'] = [{'source_index': catalogue.indices(row['memory_id'])[0]}]
    return source, context, originals, item, catalogue, wire


def finish(wire, values):
    source, context, originals, item, catalogue, _ = values
    return MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(
        json.dumps(wire), source, [item], context, originals, True, review_sources=catalogue)


def test_full_review_hydrates_exact_source_memory_and_quote_before_existing_final_gate():
    values = inputs()
    source, context, originals, _, catalogue, wire = values
    untouched = copy.deepcopy(wire)
    result = finish(wire, values)[0][0]
    validate_decision(result, source, context, originals)
    quotes = result.semantic_decision.evidence
    assert quotes[0].event_id == source.event_id and quotes[0].memory_id is None
    assert quotes[1].event_id == originals[0].event_id and quotes[1].memory_id == 71
    assert quotes[1].quote == originals[0].content['text']
    assert wire == untouched
    assert provenance(result)['payload_digest']
    assert [b.memory_id for b in catalogue.bindings] == [None, 71, 72]


@pytest.mark.parametrize('bad', [-1, 99, True, False, '1', 1.0, None, [], {}])
def test_indices_are_strict_bounded_choices_without_coercion_or_guessing(bad):
    values = inputs()
    wire = values[-1]
    wire['state_review'][0]['evidence'][0]['source_index'] = bad
    with pytest.raises(ValueError) as error:
        finish(wire, values)
    assert error.value.diagnostics[0]['category'] == 'selection'
    assert error.value.diagnostics[0]['allowed_source_indices'] == values[-2].indices(71)


@pytest.mark.parametrize('field,value', [('event_id', 'wrong'), ('quote', 'invented'), ('memory_id', 71), ('hash', 'invented')])
def test_model_generated_integrity_fields_are_rejected_not_repaired(field, value):
    values = inputs()
    wire = values[-1]
    wire['state_review'][0]['evidence'][0][field] = value
    with pytest.raises(EvidenceIntegrityError) as error:
        finish(wire, values)
    assert error.value.diagnostics[0]['category'] == 'integrity'


def test_same_original_for_two_memories_does_not_make_their_choices_interchangeable():
    source = event('A new unrelated fact.')
    older = event('Two independent restrictions.', when=NOW-timedelta(days=1))
    catalogue = build_review_sources(source, [memory(71, 'First', older), memory(72, 'Second', older)], [older])
    first, second = catalogue.indices(71)[0], catalogue.indices(72)[0]
    assert catalogue.bindings[first].event_id == catalogue.bindings[second].event_id
    assert first != second
    with pytest.raises(ValueError):
        hydrate_review({'state_review': [{'memory_id': 72, 'evidence': [{'source_index': first}]}]}, catalogue)


def test_replacement_and_identity_can_select_one_binding_with_distinct_roles():
    values = inputs()
    wire = values[-1]
    decision_wire = wire['memories'][0]['semantic_decision']
    decision_wire['identity'] = 'context'
    decision_wire['evidence'].append({'source_index': values[-2].indices(71)[0], 'role': 'identity'})
    wire['memories'][0]['context_memory_ids'] = [71]
    result = finish(wire, values)[0][0]
    assert result.context_memory_ids == [71]
    assert {quote.role for quote in result.semantic_decision.evidence} == {'fact', 'identity', 'replacement'}


@pytest.mark.parametrize('fault', ['wrong_state', 'missing_fact', 'duplicate', 'role', 'extra', 'missing_old_state', 'missing_identity'])
def test_source_choices_cannot_bypass_existing_state_or_semantic_contracts(fault):
    values = inputs()
    wire = values[-1]
    quotes = wire['memories'][0]['semantic_decision']['evidence']
    if fault == 'wrong_state':
        wire['state_review'][0]['evidence'] = [{'source_index': values[-2].indices(72)[0]}]
    elif fault == 'missing_fact':
        quotes.pop(0)
    elif fault == 'duplicate':
        quotes.append(copy.deepcopy(quotes[0]))
    elif fault == 'role':
        quotes[0]['role'] = 'unknown'
    elif fault == 'extra':
        quotes[0]['unexpected'] = True
    elif fault == 'missing_old_state':
        wire['state_review'].pop()
    else:
        wire['memories'][0]['context_memory_ids'] = [71]
        wire['memories'][0]['semantic_decision']['identity'] = 'context'
    with pytest.raises(ValueError):
        finish(wire, values)


@pytest.mark.parametrize('field', ['tenant_id', 'user_id', 'agent_id'])
def test_catalogue_rejects_alien_sources_and_memories_before_model_call(field):
    source = event('A new fact.')
    older = event('An old fact.', when=NOW-timedelta(days=1))
    setattr(older, field, 'alien')
    with pytest.raises(EvidenceIntegrityError):
        build_review_sources(source, [], [older])
    older = event('An old fact.', when=NOW-timedelta(days=1))
    candidate = memory(71, 'Old', older)
    setattr(candidate, field, 'alien')
    with pytest.raises(EvidenceIntegrityError):
        build_review_sources(source, [candidate], [older])


def test_future_sources_and_conflicting_originals_are_rejected_without_model_repair():
    source = event('Current.')
    future = event('Future.', when=NOW+timedelta(days=1))
    with pytest.raises(EvidenceIntegrityError):
        build_review_sources(source, [], [future])
    conflicting = event('Different content.', event_id=source.event_id)
    with pytest.raises(EvidenceIntegrityError):
        build_review_sources(source, [], [conflicting])


def test_absent_original_allows_retention_only_and_does_not_generate_evidence():
    source = event('An independent fact.')
    old_source = event('Not visible.', when=NOW-timedelta(days=1))
    old = memory(71, 'Old', old_source)
    catalogue = build_review_sources(source, [old], [])
    assert catalogue.indices(71) == []
    item = ExtractedMemory(memory_type='fact', content=source.content['text'])
    internal = reviewed_payload([item], [decision(source)], context=[old])
    internal['memories'][0]['semantic_decision']['evidence'] = [{'source_index': 0, 'role': 'fact'}]
    result = MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(
        json.dumps(internal), source, [item], [old], [], False, review_sources=catalogue)
    assert len(result[0]) == 1


def test_long_unresolved_original_uses_selected_exact_bounded_fragment():
    source = event('x' * 2500)
    catalogue = build_review_sources(source, [], [])
    assert [len(entry.quote_source) for entry in catalogue.bindings] == [1000, 1000, 500]
    item = ExtractedMemory(memory_type='fact', content='Unresolved statement.')
    wire = reviewed_payload([item], [decision(event('placeholder'))])
    wire['memories'][0]['semantic_decision'].update(identity='unresolved', evidence=[{'source_index': 2, 'role': 'fact'}])
    result = MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(
        json.dumps(wire), source, [item], [], [], True, review_sources=catalogue)[0][0]
    assert result.content == source.content['text'][2000:]


def test_catalogue_snapshots_text_before_model_response():
    values = inputs()
    source, _, _, _, catalogue, wire = values
    original = source.content['text']
    source.content = {'text': 'Changed after request'}
    hydrated = hydrate_review(wire, catalogue)
    assert hydrated['memories'][0]['semantic_decision']['evidence'][0]['quote'] == original
    with pytest.raises(ValueError):
        finish(wire, values)


@pytest.mark.parametrize('review_index', [0, 1])
def test_archived_u05_wrong_uuid_responses_are_still_rejected(review_index):
    source, context, originals = recorded_inputs(RECORD)
    service = MemoryExtractor.__new__(MemoryExtractor)
    drafts, _, _ = service._prepare_draft(RECORD['draft_response'])
    with pytest.raises(ValueError):
        service._finish_semantic_review(RECORD['review_responses'][review_index], source, drafts, context, originals, True)
    with pytest.raises(EvidenceIntegrityError):
        service._finish_semantic_review(RECORD['review_responses'][review_index], source, drafts, context, originals, True,
                                        review_sources=build_review_sources(source, context, originals))


@pytest.mark.parametrize('review_index', [0, 1])
def test_archived_u05_decisions_with_authored_indices_hydrate_exact_originals(review_index):
    """Authored new wire selection, not a new provider response or fuzzy UUID repair."""
    source, context, originals = recorded_inputs(RECORD)
    catalogue = build_review_sources(source, context, originals)
    wire = json.loads(RECORD['review_responses'][review_index])
    for item in wire['memories']:
        item['semantic_decision']['evidence'] = [{'source_index': 0, 'role': 'fact'}, {'source_index': 0, 'role': 'time'}]
    for row in wire['state_review']:
        row['evidence'] = [{'source_index': catalogue.indices(row['memory_id'])[0]}]
    hydrated = hydrate_review(wire, catalogue)
    row = next(row for row in hydrated['state_review'] if row['memory_id'] == 7259)
    expected = RECORD['recorded_diagnostics'][review_index][0]['allowed_sources'][0]
    assert row['evidence'] == [{'event_id': expected['event_id'], 'quote': expected['quote_source']}]
    service = MemoryExtractor.__new__(MemoryExtractor)
    drafts, _, _ = service._prepare_draft(RECORD['draft_response'])
    result = service._finish_semantic_review(json.dumps(wire), source, drafts, context, originals, True, review_sources=catalogue)
    for item in result[0]:
        validate_decision(item, source, context, originals)
        assert MemoryPersistenceService._source_ids(item, source.event_id, {}) == [source.event_id]


def service_with_wire(draft, replies, asynchronous):
    service = MemoryExtractor.__new__(MemoryExtractor)
    service.model = 'offline'
    create = AsyncMock(side_effect=[response(draft), *[response(reply) for reply in replies]]) if asynchronous else Mock(
        side_effect=[response(draft), *[response(reply) for reply in replies]])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    service.client = service.async_client = client
    return service, create


@pytest.mark.asyncio
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('repair_valid', [False, True])
async def test_live_path_uses_same_indices_one_selection_correction_and_raw_diagnostics(asynchronous, repair_valid):
    source, context, originals, item, _, good = inputs()
    bad = copy.deepcopy(good)
    bad['state_review'][0]['evidence'][0]['source_index'] = 999
    service, create = service_with_wire({'memories': [item.model_dump(mode='json')]}, [bad, good if repair_valid else bad], asynchronous)
    with collect_model_usage(capture_outputs=True) as usage:
        if repair_valid:
            result = await service.extract_async(source, context, source_events=originals) if asynchronous else service.extract(source, context, source_events=originals)
            assert result.semantic_review_attempts == 2
        else:
            with pytest.raises(ValueError):
                if asynchronous:
                    await service.extract_async(source, context, source_events=originals)
                else:
                    service.extract(source, context, source_events=originals)
    assert create.call_count == usage.total_calls == 3
    original = json.loads(create.call_args_list[1].kwargs['messages'][1]['content'])
    repair = create.call_args_list[2].kwargs['messages']
    assert repair[:2] == create.call_args_list[1].kwargs['messages']
    assert json.loads(repair[-1]['content'])['review_contract'] == original['review_contract']
    assert 'Select allowed integer source_index' in json.loads(repair[-1]['content'])['instruction']
    assert json.loads(usage.model_outputs[1]['output']) == bad
    assert usage.model_outputs[1]['validation_errors'][0]['category'] == 'selection'


@pytest.mark.asyncio
@pytest.mark.parametrize('asynchronous', [False, True])
async def test_live_integrity_violation_is_not_sent_back_for_uuid_copying(asynchronous):
    source, context, originals, item, _, wire = inputs()
    wire['state_review'][0]['evidence'][0]['event_id'] = 'wrong UUID'
    service, create = service_with_wire({'memories': [item.model_dump(mode='json')]}, [wire], asynchronous)
    with collect_model_usage(capture_outputs=True) as usage:
        with pytest.raises(EvidenceIntegrityError):
            if asynchronous:
                await service.extract_async(source, context, source_events=originals)
            else:
                service.extract(source, context, source_events=originals)
    assert create.call_count == usage.total_calls == 2
    assert usage.model_outputs[-1]['validation_errors'][0]['category'] == 'integrity'


@pytest.mark.asyncio
async def test_parallel_requests_bind_identical_indices_to_their_own_sources():
    sources = [event('It arrived.', user_id='first'), event('It arrived.', user_id='second')]
    older = [event('A package is expected.', user_id='first', when=NOW-timedelta(days=1)),
             event('Another package is expected.', user_id='second', when=NOW-timedelta(days=1))]
    contexts = [[memory(71+i, 'Package', old)] for i, old in enumerate(older)]

    async def create(**kwargs):
        await asyncio.sleep(0)
        messages = kwargs['messages']
        try:
            request = json.loads(messages[1]['content'])
        except ValueError:
            return response({'memories': [{'memory_type': 'event', 'content': 'It arrived.'}]})
        identifier = request['current_memories'][0]['id']
        return response({'memories': [{'memory_type': 'event', 'content': 'The package arrived.',
            'operation': 'assert', 'context_memory_ids': [identifier], 'semantic_decision': {
                'identity': 'context', 'time_supported': True, 'replacement_supported': False,
                'explanation': 'Authored contextual decision',
                'evidence': [{'source_index': 0, 'role': 'fact'}, {'source_index': 1, 'role': 'identity'}]}}],
            'original_checked': True,
            'draft_coverage': [{'draft_index': 0, 'result_indices': [0], 'disposition': 'corrected', 'reason': 'Authored'}],
            'state_review': [{'memory_id': identifier, 'disposition': 'retained', 'result_indices': [],
                'reason': 'Authored independent state', 'evidence': [{'source_index': 1}]}]})

    service = MemoryExtractor.__new__(MemoryExtractor)
    service.model = 'offline'
    service.async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    results = await asyncio.gather(*(service.extract_async(source, context, source_events=[old])
                                    for source, context, old in zip(sources, contexts, older, strict=True)))
    for result, source, context, old in zip(results, sources, contexts, older, strict=True):
        item = result.memories[0]
        assert item.semantic_decision.evidence[0].event_id == source.event_id
        assert item.semantic_decision.evidence[1].event_id == old.event_id
        assert item.semantic_decision.evidence[1].memory_id == context[0].id
        validate_decision(item, source, context, [old])


@pytest.mark.asyncio
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('blank', [None, ''])
async def test_blank_review_gets_one_correction_with_raw_response_preserved(asynchronous, blank):
    source, context, originals, item, _, good = inputs()
    service, create = service_with_wire({'memories': [item.model_dump(mode='json')]}, [good, good], asynchronous)
    empty = response({})
    empty.choices[0].message.content = blank
    create.side_effect = [response({'memories': [item.model_dump(mode='json')]}), empty, response(good)]
    with collect_model_usage(capture_outputs=True) as usage:
        result = await service.extract_async(source, context, source_events=originals) if asynchronous else service.extract(source, context, source_events=originals)
    assert result.semantic_review_attempts == 2 and create.call_count == 3
    assert usage.model_outputs[1]['output'] == blank
    assert usage.model_outputs[1]['validation_errors']
