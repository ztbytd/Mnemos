"""Model switches must not silently reuse an unrelated text tokenizer."""

from datetime import datetime
from types import SimpleNamespace

from mnemos.core.retrieval import service as recall_module
from mnemos.core.retrieval.service import RecallService
from mnemos.utils import token_budget


def test_unbound_tokenizer_file_falls_back_to_declared_estimate(monkeypatch):
    def unexpected(_path):
        raise AssertionError("wrong-model tokenizer must not be loaded")

    monkeypatch.setattr(token_budget, "JsonTokenizerCounter", unexpected)
    counter = token_budget.build_text_token_counter(
        model="new-model", method="tokenizer_json",
        tokenizer_path="a.json", tokenizer_model="old-model",
    )

    result = counter.count("中文")
    assert result.method == "utf8_estimate"
    assert result.exact_request_count is False


def test_configured_model_switch_rebuilds_counter(monkeypatch):
    current = {"model": "model-a"}
    settings = SimpleNamespace(
        model_provider=lambda _kind: (current["model"], "", ""),
        chat_token_counter="configured",
        chat_tokenizer_path="",
        chat_tokenizer_model="",
    )
    builds = []

    class FakeCounter:
        def __init__(self, model):
            self.model = model

        def count(self, text):
            return token_budget.TokenCount(len(text), self.model)

    def build(**kwargs):
        builds.append(kwargs["model"])
        return FakeCounter(kwargs["model"])

    monkeypatch.setattr(recall_module, "settings", settings)
    monkeypatch.setattr(recall_module, "build_text_token_counter", build)
    service = RecallService.__new__(RecallService)
    evidence = [SimpleNamespace(memory=SimpleNamespace(content="证据"), source_events=[])]

    assert service._count_evidence_tokens(evidence).method == "model-a"
    assert service._count_evidence_tokens(evidence).method == "model-a"
    current["model"] = "model-b"
    assert service._count_evidence_tokens(evidence).method == "model-b"
    assert builds == ["model-a", "model-b"]


def test_external_counter_receives_configured_model_without_name_branches():
    seen = []

    class CustomCounter:
        def count(self, text):
            return token_budget.TokenCount(len(text), "custom_text")

    def factory(model, path):
        seen.append((model, path))
        return CustomCounter()

    token_budget.register_text_token_counter("test_external", factory)
    counter = token_budget.build_text_token_counter(
        model="any-future-model", method="test_external",
        tokenizer_path="provider-config",
    )

    assert seen == [("any-future-model", "provider-config")]
    assert counter.count("你好").method == "custom_text"


def test_history_source_preview_budget_counts_every_selected_original(monkeypatch):
    captured = []
    settings = SimpleNamespace(
        model_provider=lambda _kind: ("configured-model", "", ""),
        chat_token_counter="configured", chat_tokenizer_path="",
        chat_tokenizer_model="",
    )

    class FakeCounter:
        def count(self, value):
            captured.append(value)
            return token_budget.TokenCount(len(value), "fake")

    monkeypatch.setattr(recall_module, "settings", settings)
    monkeypatch.setattr(
        recall_module, "build_text_token_counter", lambda **_: FakeCounter(),
    )
    service = RecallService.__new__(RecallService)
    evidence = [
        SimpleNamespace(
            memory=SimpleNamespace(content=f"记忆 {index}"),
            source_events=[SimpleNamespace(
                event_id=f"event-{index}", event_type="message",
                content={"text": "原文" + str(index) + "X" * 50},
                created_at=datetime(2026, 9, 26),
            )],
        )
        for index in range(3)
    ]
    result = service._count_evidence_tokens(evidence, include_l0=True)
    assert result.tokens == len(captured[0])
    assert "event-1" in captured[0]
    assert "event-2" in captured[0]
    assert "X" * 30 in captured[0]
