"""Eligibility must never guess whether user text contains durable memory."""

from uuid import uuid4

import pytest

from mnemos.core.ingestion.classifier import ExtractionClassifier
from mnemos.storage.models import RawEvent


def _event(text: str, *, role: str = "user", event_type: str = "message") -> RawEvent:
    return RawEvent(
        event_id=uuid4(), tenant_id="test", user_id="user",
        event_type=event_type, content={"role": role, "text": text},
    )


@pytest.mark.parametrize(
    "text",
    ["好", "我是谁？", "我家在厦门", "我在海源中学任教", "你好，我现在养两只猫"],
)
def test_user_text_reaches_extractor_regardless_of_phrase(text: str) -> None:
    assert ExtractionClassifier().should_extract(_event(text))


@pytest.mark.parametrize("role", ["assistant", "system", "tool"])
def test_non_user_messages_never_become_user_memory(role: str) -> None:
    assert not ExtractionClassifier().should_extract(_event("用户住在杭州", role=role))


@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_empty_user_text_is_skipped(text: str) -> None:
    assert not ExtractionClassifier().should_extract(_event(text))


def test_message_text_must_come_from_declared_field() -> None:
    event = _event("hello")
    event.content = {"unrelated": "用户住在杭州"}
    assert not ExtractionClassifier().should_extract(event)


def test_non_message_event_policy_is_explicit() -> None:
    classifier = ExtractionClassifier()
    assert classifier.should_extract(_event("", event_type="action"))
    assert classifier.should_extract(_event("", event_type="system"))
    assert not classifier.should_extract(_event("", event_type="unknown"))
