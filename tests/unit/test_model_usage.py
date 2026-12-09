from mnemos.utils.model_usage import collect_model_usage, record_model_usage


def test_usage_collector_records_actual_provider_counts_by_kind() -> None:
    with collect_model_usage() as usage:
        record_model_usage(
            kind="chat",
            prompt_tokens=120,
            completion_tokens=30,
        )
        record_model_usage(kind="embedding", prompt_tokens=18)

    assert usage.total_calls == 2
    assert usage.prompt_tokens == 138
    assert usage.completion_tokens == 30
    assert usage.by_kind["chat"].calls == 1
    assert usage.by_kind["embedding"].prompt_tokens == 18


def test_usage_collector_does_not_accept_mock_or_negative_token_counts() -> None:
    with collect_model_usage() as usage:
        record_model_usage(
            kind="chat",
            prompt_tokens=object(),
            completion_tokens=-1,
        )

    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0


def test_usage_collector_accepts_measured_batch_call_counts() -> None:
    with collect_model_usage() as usage:
        record_model_usage(
            kind="baseline",
            calls=3,
            prompt_tokens=240,
            completion_tokens=60,
        )
        record_model_usage(kind="embedding", calls=0)

    assert usage.total_calls == 3
    assert usage.by_kind["baseline"].calls == 3
    assert "embedding" not in usage.by_kind


def test_external_baseline_records_wrapper_usage_by_kind() -> None:
    from evaluation.baselines.external_open_source import ExternalOpenSourceBaseline

    with collect_model_usage() as usage:
        ExternalOpenSourceBaseline._record_usage(
            {
                "usage": {
                    "llm_calls": 2,
                    "embedding_calls": 3,
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "embedding_tokens": 48,
                    "missing_usage_calls": 0,
                }
            }
        )

    assert usage.by_kind["baseline"].calls == 2
    assert usage.by_kind["baseline"].prompt_tokens == 100
    assert usage.by_kind["embedding"].calls == 3
    assert usage.by_kind["embedding"].prompt_tokens == 48


def test_external_baseline_rejects_missing_provider_usage() -> None:
    import pytest

    from evaluation.baselines.external_open_source import ExternalOpenSourceBaseline

    with pytest.raises(RuntimeError, match="低估成本"):
        ExternalOpenSourceBaseline._record_usage(
            {"usage": {"missing_usage_calls": 1}}
        )

    with pytest.raises(RuntimeError, match="缺少 usage"):
        ExternalOpenSourceBaseline._record_usage({"results": []})
