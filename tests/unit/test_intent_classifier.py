"""Intent classification uses the model contract and a safe failure route."""

from unittest.mock import AsyncMock, MagicMock, Mock
import json

import pytest

from mnemos.config.settings import settings
from mnemos.core.retrieval import intent as intent_module
from mnemos.core.retrieval.intent import (
    IntentClassifier,
    MemoryNeed,
    QueryIntent,
    TemporalFocus,
)


@pytest.mark.parametrize("payload", [
    None, "", "{}", "[]", "null", '{"intent":"task"}',
    '{"intent":"chat","confidence":true}',
    '{"intent":"chat","confidence":0.8,"memory_need":"probe"}',
    '{"intent":"chat","confidence":0.8,"memory_need":"invalid"}',
])
@pytest.mark.asyncio
async def test_invalid_decision_records_reason_and_keeps_a_history_probe(payload):
    response = _response("task")
    response.choices[0].message.content = payload
    client = Mock()
    client.chat.completions.create = AsyncMock(return_value=response)
    result = await IntentClassifier(async_client=client).classify_detailed_async("调整前的地点？")
    assert result.memory_need == MemoryNeed.PROBE and result.include_historical_evidence
    assert result.classification_reason == "invalid_response"
    assert result.classification_response == payload


@pytest.mark.parametrize("query,intent", [("你好", "chat"), ("解释光合作用", "chat"), ("再改一下", "unknown")])
def test_valid_no_memory_decision_stays_distinct_from_failure(query, intent):
    from mnemos.core.retrieval.router import IntentRouter
    response = _response(intent)
    response.choices[0].message.content = json.dumps({
        "intent": intent, "confidence": .95, "memory_need": "none",
        "lookup_clues": [], "answer_target": None,
    })
    client = Mock()
    client.chat.completions.create.return_value = response
    result = IntentClassifier(client=client).classify_detailed(query)
    assert result.classification_status == "model" and result.classification_reason is None
    assert not IntentRouter().route(result.intent, memory_need=result.memory_need).retrieve_memory


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_no_memory_cannot_veto_its_own_declared_fact_time(asynchronous):
    query = "现在香草盆栽按什么标准浇水？"
    response = _response("chat")
    response.choices[0].message.content = json.dumps({
        "intent": "chat", "confidence": .96, "temporal_focus": "current",
        "lookup_clues": [], "answer_target": None, "include_historical_evidence": False,
        "entity_clues": [], "memory_need": "none"})
    client = Mock()
    client.chat.completions.create = (AsyncMock if asynchronous else Mock)(return_value=response)
    classifier = IntentClassifier(**{"async_client" if asynchronous else "client": client})
    result = (await classifier.classify_detailed_async(query) if asynchronous
              else classifier.classify_detailed(query))
    assert result.memory_need == MemoryNeed.PROBE
    assert result.lookup_clues == (query,) and result.answer_target == query
    assert result.classification_reason == "invalid_response"


def _response(intent: str, confidence: object = 0.8) -> Mock:
    response = MagicMock()
    response.choices[0].message.content = (
        f'{{"intent":"{intent}","confidence":{confidence}}}'
    )
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 2
    return response


@pytest.mark.parametrize(
    ("intent_model", "expected_model"),
    [("", "extraction-only"), ("intent-only", "intent-only")],
)
def test_intent_model_can_be_configured_independently(
    monkeypatch: pytest.MonkeyPatch, intent_model: str, expected_model: str
) -> None:
    monkeypatch.setattr(settings, "extraction_model", "extraction-only")
    monkeypatch.setattr(settings, "intent_model", intent_model)
    monkeypatch.setattr(settings, "intent_base_url", "")
    client = Mock()
    client.chat.completions.create.return_value = _response("task")

    classifier = IntentClassifier(client=client)
    classifier.classify("测试问题")

    assert classifier.model == expected_model
    assert client.chat.completions.create.call_args.kwargs["model"] == expected_model


@pytest.mark.parametrize(
    (
        "intent_base_url",
        "intent_api_key",
        "expected_base_url",
        "expected_api_key",
        "expected_model",
    ),
    [
        ("", "", "https://general.example/v1", "general-key", "new-model"),
        ("", "intent-key", "https://general.example/v1", "intent-key", "new-model"),
        (
            "https://intent.example/v1",
            "intent-key",
            "https://intent.example/v1",
            "intent-key",
            "new-model",
        ),
        (
            "https://intent.example/v1",
            "",
            "https://general.example/v1",
            "general-key",
            "general-model",
        ),
    ],
)
def test_intent_provider_configuration(
    monkeypatch: pytest.MonkeyPatch,
    intent_base_url: str,
    intent_api_key: str,
    expected_base_url: str,
    expected_api_key: str,
    expected_model: str,
) -> None:
    monkeypatch.setattr(settings, "openai_base_url", "https://general.example/v1")
    monkeypatch.setattr(settings, "openai_api_key", "general-key")
    monkeypatch.setattr(settings, "extraction_model", "general-model")
    monkeypatch.setattr(settings, "intent_model", "new-model")
    monkeypatch.setattr(settings, "intent_base_url", intent_base_url)
    monkeypatch.setattr(settings, "intent_api_key", intent_api_key)
    sync_factory = Mock()
    async_factory = Mock()
    monkeypatch.setattr(intent_module, "OpenAI", sync_factory)
    monkeypatch.setattr(intent_module, "AsyncOpenAI", async_factory)

    classifier = IntentClassifier()

    assert classifier.model == expected_model
    assert classifier.client is sync_factory.return_value
    assert classifier.async_client is async_factory.return_value
    assert sync_factory.call_args.kwargs["base_url"] == expected_base_url
    assert sync_factory.call_args.kwargs["api_key"] == expected_api_key
    assert async_factory.call_args.kwargs["base_url"] == expected_base_url
    assert async_factory.call_args.kwargs["api_key"] == expected_api_key


def test_pending_intent_provider_without_general_key_has_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "intent_base_url", "https://intent.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "")
    monkeypatch.setattr(settings, "intent_model", "new-model")
    monkeypatch.setattr(settings, "extraction_model", "general-model")

    classifier = IntentClassifier()

    assert classifier.model == "general-model"
    assert classifier.client is None
    assert classifier.async_client is None


@pytest.mark.parametrize("intent", ["chat", "task", "review", "history", "unknown"])
def test_sync_model_classification(intent: str) -> None:
    client = Mock()
    client.chat.completions.create.return_value = _response(intent)
    classifier = IntentClassifier(client=client)
    result, confidence = classifier.classify("任意用户查询")
    assert result == QueryIntent(intent)
    assert confidence == (0.0 if intent == "unknown" else 0.8)
    assert (
        client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        == "任意用户查询"
    )


@pytest.mark.asyncio
async def test_async_model_classification_uses_async_client() -> None:
    client = Mock()
    client.chat.completions.create = AsyncMock(return_value=_response("review"))
    classifier = IntentClassifier(async_client=client)
    assert await classifier.classify_async("核对证据") == (QueryIntent.REVIEW, 0.8)
    client.chat.completions.create.assert_awaited_once()


@pytest.mark.parametrize("reply", [_response("invalid"), _response("task", '"bad"')])
def test_invalid_model_output_falls_back_to_bounded_probe(reply: Mock) -> None:
    """An unparseable reply must not quietly convert a question into a refusal."""
    client = Mock()
    client.chat.completions.create.return_value = reply
    result = IntentClassifier(client=client).classify_detailed("问题")
    assert result.intent == QueryIntent.CHAT
    assert result.confidence == 0.0
    assert result.memory_need == MemoryNeed.PROBE
    assert result.lookup_clues == ("问题",)
    assert result.answer_target == "问题"


def test_provider_failure_probes_instead_of_skipping_retrieval() -> None:
    from mnemos.core.retrieval.router import IntentRouter

    client = Mock()
    client.chat.completions.create.side_effect = RuntimeError("provider down")
    result = IntentClassifier(client=client).classify_detailed("晚餐调到了几点？")
    assert result.memory_need == MemoryNeed.PROBE
    assert result.lookup_clues == ("晚餐调到了几点？",)
    # The decisive consequence: the fallback still looks for evidence.
    assert IntentRouter().route(
        result.intent, memory_need=result.memory_need
    ).retrieve_memory


def test_empty_query_does_not_probe_or_call_provider() -> None:
    client = Mock()
    result = IntentClassifier(client=client).classify_detailed("  ")
    assert result.intent == QueryIntent.UNKNOWN
    assert result.memory_need is None
    assert result.lookup_clues == ()
    assert IntentClassifier(client=client).classify("  ") == (QueryIntent.UNKNOWN, 0.0)
    client.chat.completions.create.assert_not_called()


def test_temporal_focus_is_separate_from_task_intent() -> None:
    client = Mock()
    client.chat.completions.create.return_value = _response("task", 0.9)
    client.chat.completions.create.return_value.choices[0].message.content = (
        '{"intent":"task","confidence":0.9,"temporal_focus":"past"}'
    )
    result = IntentClassifier(client=client).classify_detailed("用户之前的状态是什么？")
    assert result.intent == QueryIntent.TASK
    assert result.temporal_focus == TemporalFocus.PAST


def test_missing_temporal_focus_does_not_assume_current() -> None:
    client = Mock()
    client.chat.completions.create.return_value = _response("task")
    result = IntentClassifier(client=client).classify_detailed("状态是什么？")
    assert result.temporal_focus == TemporalFocus.UNKNOWN


def test_query_interpretation_keeps_entity_clues_separate_from_answer_target() -> None:
    client = Mock()
    client.chat.completions.create.return_value = _response("task", 0.9)
    client.chat.completions.create.return_value.choices[0].message.content = (
        '{"intent":"task","confidence":0.9,"temporal_focus":"unknown",'
        '"lookup_clues":["松林馆","会议","主持人","松林馆"],'
        '"answer_target":"该会议的主持人",'
        '"include_historical_evidence":true,"entity_clues":["松林馆"]}'
    )

    result = IntentClassifier(client=client).classify_detailed(
        "先前计划在松林馆举办的会议，主持人是谁？"
    )

    assert result.lookup_clues == ("松林馆", "会议", "主持人")
    assert result.answer_target == "该会议的主持人"
    assert result.temporal_focus == TemporalFocus.UNKNOWN
    assert result.include_historical_evidence is True
    assert result.entity_clues == ("松林馆",)
