"""Malformed reviews get one correction; rejected IDs never become evidence."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.evidence import SourceSpan
from mnemos.utils.model_usage import collect_model_usage


def valid_review():
    return {"coverage": {"status": "complete", "missing_elements": []},
            "answer_scope": {"status": "focused", "unnecessary_segments": [], "reason": "Answers the requested acceptance result."},
            "claim_checks": [{"index": 0, "kind": "direct_fact", "verdict": "supported", "memory_ids": [7],
                "evidence_quotes": [{"memory_id": 7, "event_id": "event-7", "quote": "设备验收通过"}]}]}


def review_case(monkeypatch, responses):
    calls = []

    class Completions:
        async def create(self, **kwargs):
            calls.append(deepcopy(kwargs))
            response = responses[min(len(calls) - 1, len(responses) - 1)]
            if isinstance(response, Exception):
                raise response
            text = response if isinstance(response, str) else json.dumps(response)
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
                                   choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    monkeypatch.setattr(settings, "chat_citation_repair_enabled", True)
    monkeypatch.setattr(settings, "chat_context_window_tokens", 32000)
    monkeypatch.setattr(settings, "chat_response_reserve_tokens", 1024)
    monkeypatch.setattr(ChatService, "_chat_provider", staticmethod(lambda: ("mock", "https://example.invalid", "test")))
    monkeypatch.setattr("mnemos.core.chat.service.AsyncOpenAI", lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=Completions())))
    memory = SimpleNamespace(memory=SimpleNamespace(id=7, content="设备验收通过"),
                             source_ref=SimpleNamespace(event_ids=["event-7"]),
                             source_events=[SimpleNamespace(event_id="event-7", content={"text": "设备验收通过"})], evidence_role="answer",
                             source_spans=[SourceSpan("event-7", "text", 0, 4, "验收通过", "value")])
    service = ChatService.__new__(ChatService)
    service.last_visible_l0_sources = {"event-7": ["设备验收通过"]}
    return service, memory, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["string_id", "uuid_id", "unknown_id", "bool_id", "malformed_json",
                                       "missing_check", "duplicate_check", "extra_assignment", "bad_verdict"])
async def test_invalid_review_is_corrected_once_with_original_response_and_bindings(monkeypatch, fault):
    rejected = valid_review()
    if fault in {"string_id", "uuid_id", "unknown_id", "bool_id"}:
        rejected["claim_checks"][0]["memory_ids"] = [{
            "string_id": "7", "uuid_id": "11111111-1111-4111-8111-111111111111",
            "unknown_id": 8, "bool_id": True,
        }[fault]]
    elif fault == "malformed_json":
        rejected = '{"claim_checks":[{"memory_ids":[11111111-1111-4111-8111-111111111111]}]}'
    elif fault == "missing_check":
        rejected["claim_checks"] = []
    elif fault == "duplicate_check":
        rejected["claim_checks"] *= 2
    elif fault == "extra_assignment":
        rejected["assignments"] = [{"index": 0, "memory_ids": [7]}]
    else:
        rejected["claim_checks"][0]["verdict"] = ["supported"]
    service, memory, calls = review_case(monkeypatch, [rejected, valid_review()])
    original = "设备验收通过【M:7】。"
    with collect_model_usage() as usage:
        answer, tokens, applied = await service._repair_missing_citations(original, [memory], question="验收结果怎么样？")
    assert len(calls) == service.citation_repair_diagnostic["review_attempts"] == 2
    assert answer == original and not applied
    assert service.citation_repair_diagnostic["coverage_status"] == "complete"
    assert tokens == {"prompt": 40, "completion": 20} and usage.total_calls == 2
    retained = service.citation_repair_diagnostic["rejected_responses"]
    assert len(retained) == 1 and retained[0]["validation_errors"]
    assert calls[1]["messages"][:2] == calls[0]["messages"]
    assert calls[1]["messages"][2]["content"] == retained[0]["raw_response"]
    feedback = json.loads(calls[1]["messages"][3]["content"])
    payload = json.loads(calls[0]["messages"][1]["content"])
    assert feedback["review_contract"] == payload["review_contract"]
    assert "direct_supported" in payload["review_contract"]["decision"]
    assert "source_refs" in payload["review_contract"]
    assert "memory_ids" not in payload["review_contract"]


@pytest.mark.asyncio
async def test_exhausted_contract_corrections_preserve_answer_and_all_failures(monkeypatch):
    invalid = valid_review()
    invalid["claim_checks"][0]["memory_ids"] = [99]
    service, memory, calls = review_case(monkeypatch, [invalid])
    original = "设备验收通过【M:7】。"
    answer, tokens, applied = await service._repair_missing_citations(original, [memory], question="验收结果怎么样？")
    assert answer == original and not applied and len(calls) == 2
    assert tokens == {"prompt": 40, "completion": 20}
    assert service.citation_repair_diagnostic["status"] == "contract_invalid"
    assert service.citation_repair_diagnostic["coverage_status"] == "uncertain"
    assert len(service.citation_repair_diagnostic["rejected_responses"]) == 2
    assert "claim_review" not in service.citation_repair_diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["network", "timeout", "server"])
async def test_provider_failure_gets_one_retry_with_same_evidence_and_shared_usage(monkeypatch, failure):
    import httpx
    from openai import APIConnectionError, APIStatusError
    request = httpx.Request("POST", "https://example.invalid")
    error = (APIConnectionError(request=request) if failure == "network" else TimeoutError() if failure == "timeout"
             else APIStatusError("transient", response=httpx.Response(503, request=request), body=None))
    service, memory, calls = review_case(monkeypatch, [error, valid_review()])
    with collect_model_usage() as usage:
        answer, _, _ = await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="验收结果？")
    assert len(calls) == 2 and usage.total_calls == 2
    assert calls[0]['messages'] == calls[1]['messages']
    assert service.citation_repair_diagnostic['coverage_status'] == 'complete'
    assert len(service.citation_repair_diagnostic['provider_failures']) == 1
    assert answer == "设备验收通过【M:7】。"


@pytest.mark.asyncio
async def test_network_and_contract_failure_share_two_attempt_cap(monkeypatch):
    from openai import APIConnectionError
    import httpx
    invalid = valid_review()
    invalid['claim_checks'][0]['memory_ids'] = ['7']
    error = APIConnectionError(request=httpx.Request('POST','https://example.invalid'))
    service, memory, calls = review_case(monkeypatch, [error, invalid, valid_review()])
    answer, _, applied = await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="验收结果？")
    assert len(calls) == 2 and not applied
    assert answer == "设备验收通过【M:7】。"
    assert service.citation_repair_diagnostic['status'] == 'contract_invalid'
    assert len(service.citation_repair_diagnostic['provider_failures']) == 1
    assert len(service.citation_repair_diagnostic['rejected_responses']) == 1


@pytest.mark.asyncio
async def test_provider_permanent_failure_is_not_retried(monkeypatch):
    from openai import APIStatusError
    import httpx
    request = httpx.Request('POST','https://example.invalid')
    error = APIStatusError('bad request', response=httpx.Response(400,request=request),body=None)
    service, memory, calls = review_case(monkeypatch,[error,valid_review()])
    await service._repair_missing_citations("设备验收通过【M:7】。",[memory],question="验收结果？")
    assert len(calls) == 1 and service.citation_repair_diagnostic['status'] == 'provider_error'


@pytest.mark.asyncio
async def test_hard_time_budget_bounds_both_attempts_and_keeps_original(monkeypatch):
    import asyncio
    service, memory, calls = review_case(monkeypatch,[valid_review()])
    async def never_returns(**kwargs):
        calls.append(kwargs)
        await asyncio.Event().wait()
    monkeypatch.setattr('mnemos.core.chat.service.AsyncOpenAI',lambda **_:SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=never_returns))))
    monkeypatch.setattr(settings,'llm_timeout',0.08)
    loop=asyncio.get_running_loop()
    started=loop.time()
    with collect_model_usage() as usage:
        answer, _, applied=await service._repair_missing_citations("设备验收通过【M:7】。",[memory],question="验收结果？")
    assert loop.time()-started < 0.5
    assert len(calls)==usage.total_calls==2 and not applied
    assert calls[0]['timeout'] <= 0.04 and calls[1]['timeout'] <= 0.08
    assert answer == "设备验收通过【M:7】。"
    assert service.citation_repair_diagnostic['status']=='timeout'
    assert len(service.citation_repair_diagnostic['provider_failures'])==2


@pytest.mark.asyncio
async def test_valid_review_has_no_additional_model_call(monkeypatch):
    service, memory, calls = review_case(monkeypatch, [valid_review()])
    await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="验收结果怎么样？")
    assert len(calls) == 1 and service.citation_repair_diagnostic["coverage_status"] == "complete"
    assert service.citation_repair_diagnostic["rejected_responses"] == []


@pytest.mark.asyncio
async def test_already_cited_claims_use_the_same_single_segment_contract(monkeypatch):
    service, memory, calls = review_case(monkeypatch, [valid_review()])
    await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="验收结果？")
    messages = calls[0]["messages"]
    schema = json.loads(messages[0]["content"].split('no answer rewrite:\n', 1)[1].split('\nReturn one', 1)[0])
    payload = json.loads(messages[1]["content"])
    assert len(payload['segments']) == 1 and payload['segments'][0]['needs_citation'] is False
    assert 'assignments' not in schema and len(schema['claim_checks']) == 1
    assert payload['review_contract']['claim_check_indices'] == [0]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_correction_budget_does_not_bypass_original_evidence_budget(monkeypatch):
    invalid = valid_review()
    invalid["claim_checks"][0]["memory_ids"] = ["7"]
    service, memory, calls = review_case(monkeypatch, [invalid])
    class Counter:
        def __init__(self): self.calls = 0
        def count(self, _text):
            self.calls += 1
            return SimpleNamespace(tokens=10 if self.calls == 1 else 40000, method="test")
    monkeypatch.setattr("mnemos.core.chat.service.build_text_token_counter", lambda **_: Counter())
    answer, _, applied = await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="验收结果怎么样？")
    assert answer == "设备验收通过【M:7】。" and not applied and len(calls) == 1
    assert service.citation_repair_diagnostic["status"] == "correction_over_budget"
    assert service.citation_repair_diagnostic["coverage_status"] == "uncertain"
