"""Each model role can select its own provider without sending shared keys to new URLs."""

import pytest

from mnemos.config.settings import Settings, settings
from mnemos.core.ingestion.extractor import MemoryExtractor
from mnemos.utils.embedding import EmbeddingService


@pytest.mark.parametrize("role", ["chat", "intent", "extraction", "embedding"])
def test_role_provider_is_independent(role: str) -> None:
    configured = Settings(
        _env_file=None,
        openai_base_url="https://general.example/v1",
        openai_api_key="general-key",
        chat_model="chat-model",
        intent_model="intent-model",
        extraction_model="extraction-model",
        embedding_model="embedding-model",
        **{f"{role}_base_url": f"https://{role}.example/v1", f"{role}_api_key": f"{role}-key"},
    )

    assert configured.model_provider(role) == (
        f"{role}-model",
        f"https://{role}.example/v1",
        f"{role}-key",
    )
    for other in {"chat", "intent", "extraction", "embedding"} - {role}:
        assert configured.model_provider(other) == (
            f"{other}-model",
            "https://general.example/v1",
            "general-key",
        )


@pytest.mark.parametrize("role", ["chat", "intent", "extraction", "embedding"])
def test_pending_role_provider_does_not_receive_general_key(role: str) -> None:
    configured = Settings(
        _env_file=None,
        openai_base_url="https://general.example/v1",
        openai_api_key="general-key",
        extraction_model="extraction-model",
        embedding_model="embedding-model",
        **{f"{role}_base_url": f"https://{role}.example/v1", f"{role}_api_key": ""},
    )

    model, base_url, api_key = configured.model_provider(role)
    assert model == ("embedding-model" if role == "embedding" else "extraction-model")
    assert base_url == "https://general.example/v1"
    assert api_key == "general-key"


def test_extraction_and_embedding_services_use_their_own_providers(monkeypatch) -> None:
    monkeypatch.setattr(settings, "extraction_model", "extraction-model")
    monkeypatch.setattr(settings, "extraction_base_url", "https://extraction.example/v1")
    monkeypatch.setattr(settings, "extraction_api_key", "extraction-key")
    monkeypatch.setattr(settings, "embedding_model", "embedding-model")
    monkeypatch.setattr(settings, "embedding_base_url", "https://embedding.example/v1")
    monkeypatch.setattr(settings, "embedding_api_key", "embedding-key")

    extractor = MemoryExtractor()
    embedding = EmbeddingService()

    assert (extractor.model, extractor.base_url, extractor.api_key) == (
        "extraction-model", "https://extraction.example/v1", "extraction-key"
    )
    assert (embedding.model, embedding.base_url, embedding.api_key) == (
        "embedding-model", "https://embedding.example/v1", "embedding-key"
    )
