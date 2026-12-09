"""Enforce comparable evidence caps before requests, including baseline history."""
import json
from types import SimpleNamespace

import pytest

from evaluation.budget import AnswerEvidenceBudget, history_evidence
from evaluation.runner import EvaluationRunner, recall_options_for_mode
from evaluation.datasets.base import Query, ScenarioType
from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService, chat_evidence_budget


@pytest.fixture
def small_budget(monkeypatch):
    monkeypatch.setattr(settings, 'token_budget', 180)
    monkeypatch.setattr(settings, 'chat_token_counter', 'conservative')
    monkeypatch.setattr(settings, 'chat_context_window_tokens', None)


def test_context_configuration_never_bypasses_common_cap(monkeypatch):
    monkeypatch.setattr(settings, 'token_budget', 65536)
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 1048576)
    assert chat_evidence_budget('问题', None) == 65536
    monkeypatch.setattr(settings, 'chat_context_window_tokens', None)
    assert chat_evidence_budget('问题', None) == 65536
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 16384)
    assert 0 < chat_evidence_budget('问题', None) < 16384


def test_history_budget_counts_dates_roles_and_chinese_without_cutting_messages(small_budget):
    history = [dict(role='user', text='[原始消息时间：2026-02-01T08:00:00+08:00]\n' + '旧' * 80),
               dict(role='assistant', text='[原始消息时间：2026-02-02T08:00:00+08:00]\n新的记录')]
    retained, trace = AnswerEvidenceBudget('问题').fit_items(history, history_evidence, keep_latest=True)
    assert retained == history[1:]
    assert len(history) == 2
    assert trace['delivered_tokens'] == len(json.dumps(
        [{'role': 'assistant', 'content': history[1]['text']}], ensure_ascii=False,
    ).encode())
    assert trace['delivered_tokens'] <= 180 < trace['original_tokens']
    assert trace['truncated'] and trace['count_method'] == 'utf8_estimate'


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['history_concat', 'open_source'])
async def test_runner_limits_actual_baseline_input_and_preserves_ranking(small_budget, monkeypatch, mode):
    calls = []
    async def generate(self, prompt, question, history):
        calls.append((prompt, history))
        return '回答', None
    monkeypatch.setattr(ChatService, '_generate_reply', generate)
    runner = EvaluationRunner(SimpleNamespace(session=object()), SimpleNamespace(), mode=mode)
    runner.event_history[('t', 'u')] = [
        {'role':'user', 'timestamp':'2026-02-01', 'text':'旧' * 200},
        {'role':'user', 'timestamp':'2026-02-02', 'text':'保留事实'},
    ]
    async def recall(**kwargs):
        return [SimpleNamespace(content='保留事实', source_event_ids=['e1'], traceable=True),
                SimpleNamespace(content='低优先级' * 200, source_event_ids=['e2'], traceable=True)]
    runner.external_baseline = SimpleNamespace(recall=recall)
    query = Query('q', 't', 'u', '问题', [], ScenarioType.SIMPLE_RECALL, None)
    result = (await runner._run_recall_phase([query], False))[0]
    assert result.is_success, result.error
    assert len(calls) == 1
    assert '保留事实' in str(calls[0])
    assert '旧旧旧' not in str(calls[0]) and '低优先级' not in str(calls[0])
    trace = result.retrieval_trace['answer_evidence_budget']
    assert trace['delivered_tokens'] <= 180 and trace['truncated']
    if mode == 'open_source':
        assert result.recalled_source_event_ids == [['e1']]


def test_oversized_complete_prompt_is_blocked_before_provider_call(small_budget, monkeypatch):
    budget = AnswerEvidenceBudget('问题')
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 1024)
    monkeypatch.setattr(settings, 'chat_response_reserve_tokens', 100)
    with pytest.raises(ValueError, match='configured model context'):
        budget.check_context('指令' * 1000, '问题', None)
    with pytest.raises(ValueError, match='shared evaluation budget'):
        budget.record('证据' * 100)


def test_vector_baseline_searches_history_without_adding_other_routes_or_sources():
    options = recall_options_for_mode('no_intent')
    assert options == {'enable_intent_routing': False, 'enable_source_evidence': True,
                       'fixed_include_inactive': True}
    assert recall_options_for_mode('vector_only') == {
        'enable_intent_routing': False, 'enable_keyword': False, 'enable_temporal': False,
        'fixed_include_inactive': True,
    }
