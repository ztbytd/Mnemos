"""Evaluation costs account for intent calls on an independent model or provider."""

import pytest

from evaluation.runner import estimate_usage_cost
from mnemos.config.settings import settings
from mnemos.utils.model_usage import ModelUsage, UsageBucket


@pytest.mark.parametrize(
    (
        "intent_model",
        "intent_base_url",
        "intent_api_key",
        "intent_input_price",
        "intent_output_price",
        "expected",
    ),
    [
        ("extraction-model", "", "", -1, -1, 2.93),
        ("other-model", "", "", -1, -1, None),
        ("other-model", "", "", 0.5, 1.5, 3.53),
        ("other-model", "https://other.example/v1", "", -1, -1, 2.93),
        ("other-model", "https://other.example/v1", "", 0.5, 1.5, 2.93),
        ("other-model", "https://other.example/v1", "intent-key", -1, -1, None),
        ("other-model", "https://other.example/v1", "intent-key", 0.5, 1.5, 3.53),
        ("extraction-model", "", "", 0.5, 1.5, 3.53),
    ],
)
def test_intent_cost_uses_independent_prices_when_needed(
    monkeypatch: pytest.MonkeyPatch,
    intent_model: str,
    intent_base_url: str,
    intent_api_key: str,
    intent_input_price: float,
    intent_output_price: float,
    expected: float | None,
) -> None:
    monkeypatch.setattr(settings, "chat_model", "extraction-model")
    monkeypatch.setattr(settings, "chat_base_url", "")
    monkeypatch.setattr(settings, "chat_api_key", "")
    monkeypatch.setattr(settings, "extraction_base_url", "")
    monkeypatch.setattr(settings, "extraction_api_key", "")
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "intent_model", intent_model)
    monkeypatch.setattr(settings, "intent_base_url", intent_base_url)
    monkeypatch.setattr(settings, "intent_api_key", intent_api_key)
    monkeypatch.setattr(settings, "eval_input_cost_per_million", 0.2)
    monkeypatch.setattr(settings, "eval_output_cost_per_million", 1.2)
    monkeypatch.setattr(settings, "eval_embedding_cost_per_million", 0.13)
    monkeypatch.setattr(settings, "eval_intent_input_cost_per_million", intent_input_price)
    monkeypatch.setattr(settings, "eval_intent_output_cost_per_million", intent_output_price)
    usage = ModelUsage(
        by_kind={
            "chat": UsageBucket(calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000),
            "intent": UsageBucket(calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000),
            "embedding": UsageBucket(calls=1, prompt_tokens=1_000_000),
        }
    )

    actual = estimate_usage_cost(usage)

    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_independent_intent_price_is_not_required_without_intent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "extraction_base_url", "")
    monkeypatch.setattr(settings, "extraction_api_key", "")
    monkeypatch.setattr(settings, "chat_model", "extraction-model")
    monkeypatch.setattr(settings, "chat_base_url", "")
    monkeypatch.setattr(settings, "chat_api_key", "")
    monkeypatch.setattr(settings, "intent_model", "other-model")
    monkeypatch.setattr(settings, "intent_base_url", "https://other.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "intent-key")
    monkeypatch.setattr(settings, "eval_input_cost_per_million", 0.2)
    monkeypatch.setattr(settings, "eval_output_cost_per_million", 1.2)
    monkeypatch.setattr(settings, "eval_embedding_cost_per_million", 0.13)
    monkeypatch.setattr(settings, "eval_intent_input_cost_per_million", -1)
    monkeypatch.setattr(settings, "eval_intent_output_cost_per_million", -1)
    usage = ModelUsage(
        by_kind={
            "chat": UsageBucket(
                calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000
            )
        }
    )

    assert estimate_usage_cost(usage) == pytest.approx(1.4)


def test_rerank_usage_uses_intent_provider_price(monkeypatch) -> None:
    monkeypatch.setattr(settings, "intent_model", "intent-model")
    monkeypatch.setattr(settings, "intent_base_url", "https://intent.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "intent-key")
    monkeypatch.setattr(settings, "eval_intent_input_cost_per_million", 0.5)
    monkeypatch.setattr(settings, "eval_intent_output_cost_per_million", 1.5)
    usage = ModelUsage(
        by_kind={
            "rerank": UsageBucket(
                calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000
            )
        }
    )

    assert estimate_usage_cost(usage) == pytest.approx(2.0)


def test_semantic_review_and_reconsideration_use_extraction_price(monkeypatch) -> None:
    monkeypatch.setattr(settings, "eval_extraction_input_cost_per_million", 0.6)
    monkeypatch.setattr(settings, "eval_extraction_output_cost_per_million", 1.8)
    usage = ModelUsage(by_kind={
        "extraction_review": UsageBucket(
            calls=2, prompt_tokens=1_000_000, completion_tokens=1_000_000,
        ),
    })

    assert estimate_usage_cost(usage) == pytest.approx(2.4)


@pytest.mark.parametrize("kind", ["citation_repair", "answer_scope_rewrite"])
def test_citation_mapping_usage_uses_chat_provider_price(monkeypatch, kind) -> None:
    monkeypatch.setattr(settings, "chat_model", "citation-model")
    monkeypatch.setattr(settings, "chat_base_url", "https://chat.example/v1")
    monkeypatch.setattr(settings, "chat_api_key", "chat-key")
    monkeypatch.setattr(settings, "eval_chat_input_cost_per_million", 0.4)
    monkeypatch.setattr(settings, "eval_chat_output_cost_per_million", 1.6)
    usage = ModelUsage(by_kind={
        kind: UsageBucket(
            calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000,
        ),
    })

    assert estimate_usage_cost(usage) == pytest.approx(2.0)


def test_independently_configured_chat_with_same_model_uses_intent_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "extraction_base_url", "")
    monkeypatch.setattr(settings, "extraction_api_key", "")
    monkeypatch.setattr(settings, "chat_model", "same-model")
    monkeypatch.setattr(settings, "chat_base_url", "https://other.example/v1")
    monkeypatch.setattr(settings, "chat_api_key", "chat-key")
    monkeypatch.setattr(settings, "intent_model", "same-model")
    monkeypatch.setattr(settings, "intent_base_url", "https://other.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "intent-key")
    monkeypatch.setattr(settings, "eval_input_cost_per_million", 0.2)
    monkeypatch.setattr(settings, "eval_output_cost_per_million", 1.2)
    monkeypatch.setattr(settings, "eval_embedding_cost_per_million", 0.13)
    monkeypatch.setattr(settings, "eval_intent_input_cost_per_million", 0.3)
    monkeypatch.setattr(settings, "eval_intent_output_cost_per_million", 1.2)
    usage = ModelUsage(
        by_kind={
            "chat": UsageBucket(calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000),
            "extraction": UsageBucket(calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000),
        }
    )

    assert estimate_usage_cost(usage) == pytest.approx(2.9)


def test_independent_chat_price_is_required_for_different_model(monkeypatch) -> None:
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "extraction_base_url", "")
    monkeypatch.setattr(settings, "extraction_api_key", "")
    monkeypatch.setattr(settings, "chat_model", "chat-model")
    monkeypatch.setattr(settings, "chat_base_url", "https://chat.example/v1")
    monkeypatch.setattr(settings, "chat_api_key", "chat-key")
    monkeypatch.setattr(settings, "intent_model", "intent-model")
    monkeypatch.setattr(settings, "intent_base_url", "https://intent.example/v1")
    monkeypatch.setattr(settings, "intent_api_key", "intent-key")
    monkeypatch.setattr(settings, "eval_input_cost_per_million", 0.2)
    monkeypatch.setattr(settings, "eval_output_cost_per_million", 1.2)
    monkeypatch.setattr(settings, "eval_chat_input_cost_per_million", -1)
    monkeypatch.setattr(settings, "eval_chat_output_cost_per_million", -1)
    usage = ModelUsage(by_kind={"chat": UsageBucket(calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000)})

    assert estimate_usage_cost(usage) is None
    monkeypatch.setattr(settings, "eval_chat_input_cost_per_million", 0.4)
    monkeypatch.setattr(settings, "eval_chat_output_cost_per_million", 1.7)
    assert estimate_usage_cost(usage) == pytest.approx(2.1)


def test_baseline_cost_does_not_use_generic_provider_price(monkeypatch) -> None:
    monkeypatch.setattr(settings, "eval_input_cost_per_million", 0.2)
    monkeypatch.setattr(settings, "eval_output_cost_per_million", 1.2)
    monkeypatch.setattr(settings, "eval_baseline_input_cost_per_million", -1)
    monkeypatch.setattr(settings, "eval_baseline_output_cost_per_million", -1)
    usage = ModelUsage(by_kind={
        "baseline": UsageBucket(
            calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000,
        ),
    })

    assert estimate_usage_cost(usage) is None
    monkeypatch.setattr(settings, "eval_baseline_input_cost_per_million", 2.0)
    monkeypatch.setattr(settings, "eval_baseline_output_cost_per_million", 10.0)
    assert estimate_usage_cost(usage) == pytest.approx(12.0)
