"""Regression of original partial-citation failures and historical prompt scope."""
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService, HISTORY_EVIDENCE_RULES
from mnemos.core.review_examples import HISTORY_REVIEW_EXAMPLES
from mnemos.core.retrieval.intent import QueryIntent

CASES = json.loads((Path(__file__).parents[1] / 'fixtures/recorded_formal_v7_anomalies.json').read_text(encoding='utf-8'))


def prepare(monkeypatch, case, responses):
    calls = []
    async def create(**kwargs):
        calls.append(deepcopy(kwargs))
        value = responses[len(calls)-1]
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value, ensure_ascii=False)))])
    monkeypatch.setattr('mnemos.core.chat.service.AsyncOpenAI', lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(ChatService, '_chat_provider', staticmethod(lambda: ('mock', 'https://example.invalid', 'test')))
    monkeypatch.setattr(settings, 'chat_citation_repair_enabled', True)
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 32000)
    monkeypatch.setattr(settings, 'chat_response_reserve_tokens', 1024)
    raw = {r['event_id']: r for r in case['raw_events']}
    recalled = [SimpleNamespace(memory=SimpleNamespace(id=m['id'], content=m['content']),
                 source_ref=SimpleNamespace(event_ids=m['source_event_ids']), evidence_role='answer', source_spans=[],
                 source_events=[SimpleNamespace(event_id=e, content=raw[e]['content']) for e in m['source_event_ids'] if e in raw])
                for m in case['memories']]
    return ChatService.__new__(ChatService), recalled, calls


@pytest.mark.asyncio
@pytest.mark.parametrize('qid', ['thesis-u02-update', 'thesis-u03-update'])
async def test_original_two_claims_one_missing_citation_use_one_complete_review(monkeypatch, qid):
    case = next(c for c in CASES if c['query_id'] == qid)
    old = json.loads(case['citation_repair_diagnostic']['rejected_responses'][0]['raw_response'])
    # The formerly supported claim judgments now form the only provider list.
    review = {'coverage': old['coverage'], 'claim_checks': [{**c, 'kind': 'direct_fact'} for c in old['claim_checks']]}
    review['answer_scope'] = {'status': 'focused', 'unnecessary_segments': [], 'reason': 'The answer addresses the recorded update.'}
    service, recalled, calls = prepare(monkeypatch, case, [review])
    answer, _, applied = await service._repair_missing_citations(case['answer'], recalled,
        question=case['query_text'], evidence_block=json.dumps(case['delivered_l0_sources'], ensure_ascii=False),
        visible_l0_sources=case['delivered_l0_sources'], as_of=datetime.fromisoformat(case['as_of']))
    payload = json.loads(calls[0]['messages'][1]['content'])
    assert len(calls) == 1 and payload['review_contract']['claim_check_indices'] == [0, 1]
    assert [s['needs_citation'] for s in payload['segments']] == [True, False]
    assert 'all_segments' not in payload and 'assignment_indices' not in payload['review_contract']
    assert applied and answer != case['answer']
    assert service.citation_repair_diagnostic['after_missing'] == 0
    assert service.citation_repair_diagnostic['coverage_status'] == 'complete'
    assert all(c['citation_validity'] == 'valid' for c in service._current_answer_citations(answer, recalled, case['delivered_l0_sources']))


@pytest.mark.asyncio
async def test_history_scope_and_temporal_focus_are_passed_to_reviewer(monkeypatch):
    case = next(c for c in CASES if c['query_id'] == 'thesis-u07-temporal')
    check = {k:v for k,v in case['citation_repair_diagnostic']['claim_review'][0].items() if k != 'claim'}
    review = {'coverage': {'status': 'incomplete', 'missing_elements': ['semantic review remains explicit']},
              'claim_checks': [{**check, 'kind': 'direct_fact'}]}
    service, recalled, calls = prepare(monkeypatch, case, [review])
    answer, _, applied = await service._repair_missing_citations(case['answer'], recalled,
        question=case['query_text'], intent=QueryIntent.HISTORY, temporal_focus='past',
        evidence_block=json.dumps(case['delivered_l0_sources'], ensure_ascii=False), visible_l0_sources=case['delivered_l0_sources'])
    system = calls[0]['messages'][0]['content']
    payload = json.loads(calls[0]['messages'][1]['content'])
    assert HISTORY_EVIDENCE_RULES in system and HISTORY_REVIEW_EXAMPLES in system
    assert payload['intent'] == 'history' and payload['temporal_focus'] == 'past'
    # Prompt wiring does not silently promote a semantic partial verdict.
    assert answer == case['answer'] and not applied
    assert service.citation_repair_diagnostic['coverage_status'] == 'incomplete'
    assert len(calls) == 1


@pytest.mark.parametrize('fault', ['duplicate', 'missing', 'extra', 'string_id', 'unknown_id', 'wrong_kind', 'legacy_assignments'])
def test_unified_contract_still_rejects_invalid_rows(fault):
    rows = [{'index': i, 'kind': 'direct_fact', 'verdict': 'supported', 'memory_ids': [7]} for i in range(2)]
    review = {'coverage': {'status': 'complete', 'missing_elements': []}, 'claim_checks': rows}
    if fault == 'duplicate': rows[1]['index'] = 0
    elif fault == 'missing': rows.pop()
    elif fault == 'extra': rows.append({**rows[0], 'index': 2})
    elif fault == 'string_id': rows[0]['memory_ids'] = ['7']
    elif fault == 'unknown_id': rows[0]['memory_ids'] = [8]
    elif fault == 'wrong_kind': rows[0]['kind'] = 'invented'
    else: review['assignments'] = []
    assert ChatService._citation_review_contract_errors(review, missing_count=1, claim_count=2, valid_ids={7}, needs_coverage=True)
