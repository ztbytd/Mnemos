from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from mnemos.core.governance.rollback import RollbackService
from mnemos.storage.models import GovernanceAudit, StructuredMemory


@pytest.mark.asyncio
async def test_manual_correction_creates_version_and_governance_event(monkeypatch):
    source_event_id = uuid4()
    correction_event_id = uuid4()
    old = StructuredMemory(
        id=10,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="roleplay-agent",
        memory_type="profile",
        content="用户住在北京",
        source_event_ids=[source_event_id],
        confidence=0.8,
        recall_weight=1.0,
        valid_from=datetime.utcnow(),
    )
    corrected = StructuredMemory(
        id=11,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="roleplay-agent",
        memory_type="profile",
        content="用户住在上海",
        source_event_ids=[source_event_id, correction_event_id],
        confidence=1.0,
        recall_weight=1.0,
        valid_from=datetime.utcnow(),
        supersedes_id=10,
    )

    session = MagicMock()
    session.flush = AsyncMock()
    repo = MagicMock()
    repo.get_by_id_async = AsyncMock(return_value=old)
    repo.create_async = AsyncMock(return_value=corrected)
    repo.update_async = AsyncMock()
    raw_repo = MagicMock()
    raw_repo.create_async = AsyncMock(
        return_value=SimpleNamespace(event_id=correction_event_id)
    )

    service = RollbackService(session)
    service.repo = repo
    monkeypatch.setattr(
        "mnemos.core.governance.rollback.settings.openai_api_key", ""
    )

    with patch(
        "mnemos.core.governance.rollback.RawEventRepository",
        return_value=raw_repo,
    ):
        result = await service.correct_async(
            old.id,
            content="用户住在上海",
            reason="用户已明确更正居住地",
            operator="reviewer-1",
        )

    assert result.corrected is corrected
    assert result.invalidated is old
    assert result.vector_indexed is False
    assert old.valid_to is not None
    assert old.superseded_by_id == corrected.id
    assert corrected.supersedes_id == old.id

    create_kwargs = repo.create_async.await_args.kwargs
    assert create_kwargs["agent_id"] == "roleplay-agent"
    assert create_kwargs["source_event_ids"] == [source_event_id, correction_event_id]
    assert raw_repo.create_async.await_args.kwargs["event_type"] == "system"
    assert raw_repo.create_async.await_args.kwargs["agent_id"] == "roleplay-agent"
    assert any(
        isinstance(call.args[0], GovernanceAudit)
        and call.args[0].action == "manual_correct"
        for call in session.add.call_args_list
    )
