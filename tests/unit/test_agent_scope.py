"""Agent-scope validation and API default regression tests."""

import pytest
from pydantic import ValidationError

from mnemos.api.models import RecallRequest, WriteRequest
from mnemos.api.routes.chat import ChatRequest
from mnemos.core.agent_scope import validate_agent_id


@pytest.mark.parametrize(
    "value",
    ["default", "roleplay-agent", "novel-hero", "frontend-chat"],
)
def test_valid_agent_ids_are_canonical(value: str) -> None:
    assert validate_agent_id(f"  {value}  ") == value


@pytest.mark.parametrize(
    "value",
    ["", "bad agent", "unknown:test", "agent-a:b", "agent- bad", "\n"],
)
def test_invalid_agent_ids_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        validate_agent_id(value)


def test_api_requests_default_to_default_agent() -> None:
    write = WriteRequest(
        tenant_id="tenant-a",
        user_id="user-a",
        event_type="message",
        content={"role": "user", "text": "我喜欢咖啡"},
    )
    recall = RecallRequest(
        tenant_id="tenant-a",
        user_id="user-a",
        query="我喜欢什么？",
    )
    chat = ChatRequest(
        tenant_id="tenant-a",
        user_id="user-a",
        message="我是谁？",
    )

    assert write.agent_id == "default"
    assert recall.agent_id == "default"
    assert chat.agent_id == "default"


def test_api_requests_reject_invalid_agent_syntax() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(
            tenant_id="tenant-a",
            user_id="user-a",
            message="你好",
            agent_id="invalid:agent",
        )


def test_recall_request_rejects_manual_intent() -> None:
    with pytest.raises(ValidationError):
        RecallRequest(
            tenant_id="tenant-a",
            user_id="user-a",
            query="我喜欢什么？",
            intent="chat",
        )


@pytest.mark.parametrize(
    ("request_type", "payload", "obsolete_field"),
    [
        (
            WriteRequest,
            {
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "event_type": "message",
                "content": {"text": "你好"},
            },
            {"memory_space": "personal"},
        ),
        (
            RecallRequest,
            {
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "query": "你好",
            },
            {"memory_space": "personal"},
        ),
        (
            ChatRequest,
            {
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "message": "你好",
            },
            {"sync_extract": False},
        ),
    ],
)
def test_public_requests_reject_obsolete_fields(
    request_type, payload: dict, obsolete_field: dict
) -> None:
    with pytest.raises(ValidationError):
        request_type(**payload, **obsolete_field)
