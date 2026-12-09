"""Reject a real contradictory event without rewriting its model decision."""
import copy
import json
from pathlib import Path

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.utils.model_usage import collect_model_usage
from tests.semantic_fixtures import authored_state_review, decision, event, extractor, response, reviewed_payload
from tests.unit.test_recorded_semantic_contracts import recorded_inputs

RECORD = json.loads((Path(__file__).parents[1] / 'fixtures/recorded_temporal_review_failure.json')
                    .read_text(encoding='utf-8'))


def authored_correction():
    """Mocked correction only; no claim that the provider returned this output."""
    good = json.loads(RECORD['review_response'])
    good['memories'][1]['fact_time_scope'] = 'past'
    _, context, originals = recorded_inputs(RECORD)
    good['state_review'] = authored_state_review(good, context, originals)
    return good


def test_actual_completed_notification_future_scope_is_rejected_with_specific_diagnostic():
    source, context, originals = recorded_inputs(RECORD)
    service = MemoryExtractor.__new__(MemoryExtractor)
    drafts, _, _ = service._prepare_draft(RECORD['draft_response'])
    with collect_model_usage(capture_outputs=True) as usage:
        with pytest.raises(ValueError, match='已完成事件不得标记为未来事件') as error:
            service._finish_semantic_review(RECORD['review_response'], source, drafts, context, originals, True)
    assert len(error.value.diagnostics) == 1
    issue = error.value.diagnostics[0]
    assert issue['path'] == 'memories[1]'
    assert issue['assertion_status'] == 'completed' and issue['fact_time_scope'] == 'future'
    assert issue['declared_context_memory_ids'] == issue['quoted_identity_memory_ids'] == [6801, 6810]
    assert usage.model_outputs[0]['output'] == RECORD['review_response']
    assert usage.model_outputs[0]['validation_errors'] == error.value.diagnostics


@pytest.mark.asyncio
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('repair_valid', [False, True])
async def test_temporal_contradiction_uses_the_same_one_correction_budget(asynchronous, repair_valid):
    source, context, originals = recorded_inputs(RECORD)
    draft, bad = json.loads(RECORD['draft_response']), json.loads(RECORD['review_response'])
    good = authored_correction()
    service = extractor(draft, bad)
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    create.side_effect = [response(draft), response(bad), response(good if repair_valid else bad)]
    with collect_model_usage(capture_outputs=True) as usage:
        if repair_valid:
            result = await service.extract_async(source, context, source_events=originals) if asynchronous else \
                service.extract(source, context, source_events=originals)
            assert result.memories[1].fact_time_scope == 'past'
            assert result.memories[1].assertion_status == 'completed'
            assert result.memories[0].operation == 'replace' and result.memories[0].target_memory_id == 6810
            assert result.semantic_review_attempts == 2
        else:
            with pytest.raises(ValueError, match='已完成事件不得标记为未来事件'):
                if asynchronous:
                    await service.extract_async(source, context, source_events=originals)
                else:
                    service.extract(source, context, source_events=originals)
    assert create.call_count == usage.total_calls == 3
    feedback = json.loads(create.call_args_list[2].kwargs['messages'][-1]['content'])
    assert feedback['validation_errors'] == usage.model_outputs[1]['validation_errors']
    assert feedback['review_contract']['required_draft_indices'] == [0]
    assert 'do not merely change completed to planned' in feedback['instruction']
    assert bool(usage.model_outputs[-1]['validation_errors']) != repair_valid


@pytest.mark.asyncio
@pytest.mark.parametrize('asynchronous', [False, True])
async def test_inconsistent_draft_is_still_a_proposal_sent_to_review(asynchronous):
    source, context, originals = recorded_inputs(RECORD)
    bad = json.loads(RECORD['review_response'])
    draft = {'memories':bad['memories']}
    good = authored_correction()
    good['draft_coverage'].append(copy.deepcopy(good['draft_coverage'][0]))
    good['draft_coverage'][1]['draft_index'] = 1
    service = extractor(draft, good)
    result = await service.extract_async(source, context, source_events=originals) if asynchronous else \
        service.extract(source, context, source_events=originals)
    assert result.semantic_review_attempts == 1
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    assert create.call_count == 2
    payload = json.loads(create.call_args_list[1].kwargs['messages'][1]['content'])
    assert payload['draft_memories'][1]['fact_time_scope'] == 'future'
    assert result.memories[1].fact_time_scope == 'past'


@pytest.mark.parametrize('kind,status,scope', [
    ('event','planned','future'), ('event','completed','past'), ('event','completed','current'),
    ('event','completed','unknown'), ('event','completed',None), ('fact','completed','future'),
    ('event','cancelled','future'), ('event','possible','future'),
])
def test_time_consistency_does_not_conflate_future_plans_facts_and_completed_events(kind, status, scope):
    source = event('An explicitly reviewed synthetic temporal claim.')
    item = ExtractedMemory(memory_type=kind, content=source.content['text'],
                           assertion_status=status, fact_time_scope=scope)
    service = extractor({}, {})
    payload = reviewed_payload([item], [decision(source)])
    memories, _, _ = service._finish_semantic_review(json.dumps(payload), source, [item], [], [], True)
    assert memories[0].assertion_status == status and memories[0].fact_time_scope == scope


def test_temporal_and_identity_failures_are_both_reported_without_changing_raw_response():
    source, context, originals = recorded_inputs(RECORD)
    bad = json.loads(RECORD['review_response'])
    bad['memories'][0]['semantic_decision']['evidence'] = [
        quote for quote in bad['memories'][0]['semantic_decision']['evidence'] if quote['role'] != 'identity'
    ]
    raw = json.dumps(bad)
    with collect_model_usage(capture_outputs=True) as usage:
        with pytest.raises(ValueError) as error:
            extractor({}, {})._finish_semantic_review(raw, source, [bad], context, originals, True)
    assert [item['path'] for item in error.value.diagnostics] == ['memories[0]', 'memories[1]']
    assert usage.model_outputs[0]['output'] == raw
