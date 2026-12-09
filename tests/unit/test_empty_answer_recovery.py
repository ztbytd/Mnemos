"""No empty completion may be accepted; content recovery has one attempt."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from evaluation import runner as runner_module
from evaluation.datasets.base import Query, ScenarioType
from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService, ChatStreamContext, EmptyModelReplyError
from mnemos.utils.model_usage import collect_model_usage


def provider(monkeypatch, contents):
    calls = []
    async def create(**kwargs):
        calls.append(deepcopy(kwargs))
        value = contents[len(calls) - 1]
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(id=f'response-{len(calls)}',
                               choices=[SimpleNamespace(message=SimpleNamespace(content=value), finish_reason='stop')],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr('mnemos.core.chat.service.AsyncOpenAI', lambda **_: client)
    monkeypatch.setattr(ChatService, '_chat_provider', staticmethod(lambda: ('mock', 'https://example.invalid', 'test')))
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 32000)
    monkeypatch.setattr(settings, 'chat_response_reserve_tokens', 1024)
    service = ChatService.__new__(ChatService)
    service.has_api_key = True
    return service, calls, client


@pytest.mark.asyncio
@pytest.mark.parametrize('blank', ['', ' \n\t', None])
async def test_blank_body_is_corrected_once_with_original_context_and_cumulative_usage(monkeypatch, blank):
    service, calls, _ = provider(monkeypatch, [blank, '证据不足，无法确认。'])
    with collect_model_usage() as usage:
        answer, tokens = await service._generate_reply('original evidence', 'original question', None)
    assert answer == '证据不足，无法确认。' and tokens == {'prompt': 20, 'completion': 6}
    assert len(calls) == usage.total_calls == 2
    assert calls[1]['messages'][:2] == calls[0]['messages']
    assert service.answer_generation_diagnostic['status'] == 'corrected'
    bad = service.answer_generation_diagnostic['rejected_responses'][0]
    assert bad['raw_response']['choices'][0]['message']['content'] == blank
    assert bad['finish_reason'] == 'stop' and bad['response_id'] == 'response-1'
    assert 'rejected_response' in calls[1]['messages'][-1]['content']


@pytest.mark.asyncio
async def test_second_blank_is_failure_and_retains_both_responses_and_usage(monkeypatch):
    service, calls, _ = provider(monkeypatch, [' ', ''])
    with collect_model_usage() as usage, pytest.raises(EmptyModelReplyError):
        await service._generate_reply('evidence', 'question', None)
    assert len(calls) == usage.total_calls == 2 and usage.prompt_tokens == 20
    assert len(service.answer_generation_diagnostic['rejected_responses']) == 2
    assert service.answer_generation_diagnostic['status'] == 'empty_response'


@pytest.mark.asyncio
async def test_normal_answer_makes_one_call(monkeypatch):
    service, calls, _ = provider(monkeypatch, ['正常答案'])
    answer, tokens = await service._generate_reply('evidence', 'question', None)
    assert (answer, tokens) == ('正常答案', {'prompt': 10, 'completion': 3})
    assert len(calls) == 1 and not service.answer_generation_diagnostic['rejected_responses']


@pytest.mark.asyncio
async def test_provider_failure_during_content_correction_does_not_add_retry(monkeypatch):
    service, calls, _ = provider(monkeypatch, [' ', TimeoutError()])
    with collect_model_usage() as usage, pytest.raises(TimeoutError):
        await service._generate_reply('evidence', 'question', None)
    assert len(calls) == usage.total_calls == 2
    assert service.answer_generation_diagnostic['status'] == 'provider_error'
    assert len(service.answer_generation_diagnostic['rejected_responses']) == 1


@pytest.mark.asyncio
async def test_empty_correction_cannot_exceed_context_budget(monkeypatch):
    service, calls, _ = provider(monkeypatch, [' '])
    monkeypatch.setattr(settings, 'chat_context_window_tokens', 1025)
    with pytest.raises(EmptyModelReplyError):
        await service._generate_reply('evidence', 'question', None)
    assert len(calls) == 1 and service.answer_generation_diagnostic['status'] == 'correction_over_budget'


@pytest.mark.asyncio
async def test_empty_stream_is_corrected_once_and_cumulative_usage_is_preserved(monkeypatch):
    service, calls, client = provider(monkeypatch, ['有效正文'])
    class Stream:
        closed = False
        def __aiter__(self): return self.iterate()
        async def iterate(self):
            yield SimpleNamespace(id='stream-response', choices=[SimpleNamespace(delta=SimpleNamespace(content=' '), finish_reason='stop')],
                                  usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2))
        async def close(self): self.closed = True
    stream = Stream()
    original = client.chat.completions.create
    async def create(**kwargs):
        return stream if kwargs.get('stream') else await original(**kwargs)
    client.chat.completions.create = create
    context = ChatStreamContext('t', 'u', 'question', None, None, 0, 'evidence', [], '', 0, None, False, None)
    with collect_model_usage() as usage:
        updates = [item async for item in service.generate_reply_stream(context)]
    assert stream.closed and len(calls) == 1 and usage.total_calls == 2
    assert updates[-1]['reply'] == '有效正文'
    assert updates[-1]['token_usage'] == {'prompt': 15, 'completion': 5}
    assert service.answer_generation_diagnostic['attempts'] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['history_concat', 'full'])
async def test_evaluation_records_empty_generation_as_failed_answer_with_diagnostics(monkeypatch, mode):
    class Chat:
        def __init__(self, _): self.answer_generation_diagnostic = {'status': 'empty_response', 'rejected_responses': [{'raw_response': ' '}]}
        async def _generate_reply(self, *args, **kwargs): raise EmptyModelReplyError('empty')
        def _build_system_prompt(self, *args, **kwargs): return 'evidence', ''
        _visible_l0_sources = staticmethod(lambda *_: {})
    class Recall:
        async def recall_async(self, **_):
            from mnemos.core.retrieval.intent import QueryIntent
            return [], QueryIntent.HISTORY, 1
    monkeypatch.setattr(runner_module, 'ChatService', Chat)
    runner = runner_module.EvaluationRunner(SimpleNamespace(session=None), Recall(), mode=mode)
    q = Query('empty-query', 't', 'u', 'question', [], ScenarioType.SIMPLE_RECALL, None)
    result = (await runner._run_recall_phase([q], verbose=False))[0]
    assert not result.is_success and result.failed_stage == 'answer'
    assert result.error.startswith('EmptyModelReplyError:')
    assert result.answer_generation_diagnostic['rejected_responses'][0]['raw_response'] == ' '


@pytest.mark.asyncio
async def test_citation_review_refuses_empty_body_even_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, 'chat_citation_repair_enabled', False)
    with pytest.raises(EmptyModelReplyError):
        await ChatService.__new__(ChatService)._repair_missing_citations(' ', [])
