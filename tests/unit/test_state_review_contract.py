"""Source-bound state coverage is required, without interpreting entity strings."""
import copy
import json

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from tests.semantic_fixtures import NOW, decision, event, memory, reviewed_payload


def inputs():
    from datetime import timedelta
    old_source=event('Parts awaiting inspection; an independent assembly fault remains.',when=NOW-timedelta(days=1))
    new_source=event('The parts passed inspection.')
    old=memory(71,'Awaiting inspection',old_source)
    other=memory(72,'Independent assembly fault',old_source)
    item=ExtractedMemory(memory_type='fact',content=new_source.content['text'],operation='replace',target_memory_id=71)
    context=[old,other]
    payload=reviewed_payload([item],[decision(new_source,target=(old,old_source))],context=context,originals=[old_source])
    return new_source,context,[old_source],item,payload


@pytest.mark.parametrize('fault',['missing_list','missing_state','duplicate_id','string_id','unknown_id','false_retained',
                                 'bad_index','bad_disposition','wrong_event','fake_quote','no_quote'])
def test_old_states_cannot_be_omitted_or_bound_to_unverified_operations(fault):
    source,context,originals,item,payload=inputs()
    rows=payload['state_review']
    if fault=='missing_list':payload.pop('state_review')
    elif fault=='missing_state':rows.pop()
    elif fault=='duplicate_id':rows[1]=copy.deepcopy(rows[0])
    elif fault=='string_id':rows[0]['memory_id']='71'
    elif fault=='unknown_id':rows[0]['memory_id']=999
    elif fault=='false_retained':rows[0].update(disposition='retained',result_indices=[])
    elif fault=='bad_index':rows[0]['result_indices']=[9]
    elif fault=='bad_disposition':rows[0]['disposition']='retracted'
    elif fault=='wrong_event':rows[0]['evidence'][0]['event_id']=str(source.event_id)
    elif fault=='fake_quote':rows[0]['evidence'][0]['quote']='A fabricated cause'
    else:rows[0]['evidence']=[]
    with pytest.raises(ValueError) as error:
        MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(json.dumps(payload),source,[item],context,originals,True)
    assert any(d['path'].startswith('state_review') for d in error.value.diagnostics)


def test_retained_independent_state_and_replaced_state_are_both_accounted_for():
    source,context,originals,item,payload=inputs()
    result=MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(json.dumps(payload),source,[item],context,originals,True)
    assert result[0][0].target_memory_id==71
    assert payload['state_review'][1]['disposition']=='retained'


@pytest.mark.parametrize('operation,disposition', [('replace', 'replaced'), ('retract', 'retracted')])
def test_unresolved_target_feedback_exposes_effective_operation_and_allows_safe_correction(operation, disposition):
    source, context, originals, item, payload = inputs()
    payload['memories'][0]['operation'] = operation
    payload['memories'][0]['semantic_decision']['identity'] = 'unresolved'
    payload['state_review'][0]['disposition'] = disposition
    extractor = MemoryExtractor.__new__(MemoryExtractor)
    with pytest.raises(ValueError) as error:
        extractor._finish_semantic_review(json.dumps(payload), source, [item], context, originals, True)
    detail = next(d for d in error.value.diagnostics if d['path'] == 'state_review[0]')
    assert detail['memory_id'] == 71
    assert detail['effective_target_indices'] == []
    assert detail['effective_operations'] == [{
        'result_index': 0, 'operation': 'assert', 'target_memory_id': None,
        'identity': 'unresolved',
        'normalization_reason': 'unresolved_identity_preserves_original_without_target',
    }]
    from tests.semantic_fixtures import response
    messages = [{'role': 'system', 'content': 'Original review'},
                {'role': 'user', 'content': json.dumps({'review_contract': {}})}]
    feedback = extractor._review_feedback(messages, response(payload), error.value)
    assert json.loads(feedback[-1]['content'])['validation_errors'][0] == detail
    # Authored correction retains the uncertain old state; it must not silently
    # authorize the model's unsupported replacement or drop the new original.
    payload['memories'][0].update(operation='assert', target_memory_id=None, context_memory_ids=[])
    payload['state_review'][0].update(disposition='retained', result_indices=[],
                                     reason='Unresolved identity cannot change this state.')
    result = extractor._finish_semantic_review(json.dumps(payload), source, [item], context, originals, True)
    assert result[0][0].content == source.content['text']
    assert result[0][0].operation == 'assert' and result[0][0].target_memory_id is None


def test_unavailable_original_permits_retention_without_invented_quote():
    source,context,_,_,_=inputs()
    payload=reviewed_payload([],[],0,context=context)
    MemoryExtractor.__new__(MemoryExtractor)._finish_semantic_review(json.dumps(payload),source,[],context,[],False)


def test_truncated_source_uuid_feedback_identifies_actual_wrong_binding_and_original():
    source, context, originals, item, payload = inputs()
    full_id = str(originals[0].event_id)
    payload['state_review'][0]['evidence'][0]['event_id'] = '-'.join(full_id.split('-')[:3] + full_id.split('-')[4:])
    extractor = MemoryExtractor.__new__(MemoryExtractor)
    with pytest.raises(ValueError) as error:
        extractor._finish_semantic_review(json.dumps(payload), source, [item], context, originals, True)
    detail = next(d for d in error.value.diagnostics if d['path'] == 'state_review[0].evidence[0]')
    assert detail['memory_id'] == 71
    assert detail['actual'] == payload['state_review'][0]['evidence'][0]
    assert detail['allowed_sources'] == [{'event_id': full_id, 'quote_source': originals[0].content['text']}]
    from tests.semantic_fixtures import response
    messages = [{'role': 'system', 'content': 'Original review'},
                {'role': 'user', 'content': json.dumps({'review_contract': {'current_state_ids': [71, 72]}})}]
    feedback = extractor._review_feedback(messages, response(payload), error.value)
    assert json.loads(feedback[-1]['content'])['validation_errors'][0] == detail
    assert feedback[:2] == messages
    payload['state_review'][0]['evidence'][0]['event_id'] = full_id
    extractor._finish_semantic_review(json.dumps(payload), source, [item], context, originals, True)
