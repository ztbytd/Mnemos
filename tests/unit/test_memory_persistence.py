"""Regression tests for the shared extracted-memory persistence pipeline."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import pytest

from mnemos.core.ingestion.conflict import ConflictDetector
from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.storage.models import StructuredMemory, VectorMemory
from tests.semantic_fixtures import reviewed_storage_inputs  # noqa: F401


def _extracted(content: str, memory_type: str, attribute: str) -> ExtractedMemory:
    return ExtractedMemory(
        memory_type=memory_type,
        content=content,
        confidence=0.9,
        structured_data={
            "subject": "user",
            "attribute": attribute,
            "value": content,
            "cardinality": "multi",
        },
    )


def _created_memory(index: int, **kwargs: object) -> StructuredMemory:
    return StructuredMemory(id=index, recall_weight=1.0, **kwargs)


def test_four_new_memories_use_one_batch_embedding_request() -> None:
    extracted = [
        _extracted("用户住在杭州", "fact", "residence"),
        _extracted("用户从事软件开发", "fact", "occupation"),
        _extracted("用户喜欢咖啡", "preference", "drink"),
        _extracted("用户喜欢骑行", "preference", "activity"),
    ]
    memory_repo = Mock()
    memory_repo.get_valid_by_type.return_value = []
    memory_repo.create.side_effect = [
        _created_memory(
            index,
            **{
                "memory_id": uuid4(),
                "tenant_id": "tenant-a",
                "user_id": "user-a",
                "memory_type": item.memory_type,
                "content": item.content,
                "structured_data": item.structured_data,
                "source_event_ids": [uuid4()],
                "confidence": item.confidence,
            },
        )
        for index, item in enumerate(extracted, start=1)
    ]
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {}
    vector_repo.batch_create.return_value = []
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [
        [float(index), 0.0] for index in range(1, 5)
    ]

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        saved = MemoryPersistenceService(object(), embedding_service=embedding_service).store(
            extracted,
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
        )

    assert len(saved) == 4
    embedding_service.generate_embeddings_batch.assert_called_once_with(
        [item.content for item in extracted]
    )
    embedding_service.generate_embedding.assert_not_called()
    payloads = vector_repo.batch_create.call_args.args[0]
    assert [payload[0] for payload in payloads] == [1, 2, 3, 4]


def test_persistence_reads_and_writes_only_the_selected_agent_id() -> None:
    item = _extracted("叶良辰穿越到了天成大陆", "fact", "current_state")
    memory_repo = Mock()
    memory_repo.get_valid_by_type.return_value = []
    memory_repo.create.return_value = _created_memory(
        9,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="roleplay-agent",
        memory_type=item.memory_type,
        content=item.content,
        structured_data=item.structured_data,
        source_event_ids=[uuid4()],
        confidence=item.confidence,
    )
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {}
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [[1.0, 0.0]]

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        MemoryPersistenceService(object(), embedding_service=embedding_service).store(
            [item],
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
            agent_id="roleplay-agent",
        )

    memory_repo.get_valid_by_type.assert_called_once_with(
        tenant_id="tenant-a",
        user_id="user-a",
        memory_type="fact",
        agent_id="roleplay-agent",
    )
    assert memory_repo.create.call_args.kwargs["agent_id"] == "roleplay-agent"


def test_existing_l2_embedding_is_reused_without_external_recalculation() -> None:
    old_memory = StructuredMemory(
        id=41,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        memory_type="fact",
        content="用户住在杭州",
        structured_data={
            "subject": "user",
            "attribute": "residence",
            "value": "杭州",
            "cardinality": "single",
        },
        source_event_ids=[uuid4()],
        confidence=0.9,
        recall_weight=1.0,
    )
    new_item = _extracted("用户从事软件开发", "fact", "occupation")
    new_memory = _created_memory(
        42,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        memory_type=new_item.memory_type,
        content=new_item.content,
        structured_data=new_item.structured_data,
        source_event_ids=[uuid4()],
        confidence=new_item.confidence,
    )
    memory_repo = Mock()
    memory_repo.get_valid_by_type.return_value = [old_memory]
    memory_repo.create.return_value = new_memory
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {
        old_memory.id: VectorMemory(
            memory_id=old_memory.id,
            tenant_id="tenant-a",
            user_id="user-a",
            embedding=[1.0, 0.0],
        )
    }
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [[0.0, 1.0]]

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        MemoryPersistenceService(object(), embedding_service=embedding_service).store(
            [new_item],
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
        )

    embedding_service.generate_embeddings_batch.assert_called_once_with([new_item.content])
    payloads = vector_repo.batch_create.call_args.args[0]
    assert len(payloads) == 1
    assert payloads[0][0] == new_memory.id


def test_missing_historical_embeddings_join_the_same_unique_text_batch() -> None:
    old_memory = StructuredMemory(
        id=51,
        tenant_id="tenant-a",
        user_id="user-a",
        memory_type="fact",
        content="用户住在杭州",
        structured_data={"attribute": "residence", "value": "杭州"},
        source_event_ids=[uuid4()],
        confidence=0.9,
        recall_weight=1.0,
    )
    new_item = _extracted("用户从事软件开发", "fact", "occupation")
    memory_repo = Mock()
    memory_repo.get_valid_by_type.return_value = [old_memory]
    memory_repo.create.return_value = _created_memory(
        52,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        memory_type=new_item.memory_type,
        content=new_item.content,
        structured_data=new_item.structured_data,
        source_event_ids=[uuid4()],
        confidence=new_item.confidence,
    )
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {}
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [
        [0.0, 1.0],
        [1.0, 0.0],
    ]

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        MemoryPersistenceService(object(), embedding_service=embedding_service).store(
            [new_item],
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
        )

    embedding_service.generate_embeddings_batch.assert_called_once_with(
        [new_item.content, old_memory.content]
    )
    payloads = vector_repo.batch_create.call_args.args[0]
    assert {payload[0] for payload in payloads} == {51, 52}


def test_shared_pipeline_preserves_conflict_chain_updates() -> None:
    old_memory = StructuredMemory(
        id=61,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        memory_type="fact",
        content="用户住在杭州",
        structured_data={
            "subject": "user",
            "attribute": "residence",
            "value": "杭州",
            "cardinality": "single",
        },
        source_event_ids=[uuid4()],
        confidence=0.9,
        recall_weight=1.0,
    )
    new_item = ExtractedMemory(
        memory_type="fact",
        content="用户住在上海",
        confidence=0.95,
        operation="replace",
        target_memory_id=old_memory.id,
        structured_data={
            "subject": "user",
            "attribute": "residence",
            "value": "上海",
            "cardinality": "single",
        },
    )
    new_memory = _created_memory(
        62,
        memory_id=uuid4(),
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        memory_type=new_item.memory_type,
        content=new_item.content,
        structured_data=new_item.structured_data,
        source_event_ids=[uuid4()],
        confidence=new_item.confidence,
    )
    memory_repo = Mock()
    memory_repo.get_valid_by_type.return_value = [old_memory]
    memory_repo.get_by_id.return_value = old_memory
    memory_repo.create.return_value = new_memory
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {
        old_memory.id: VectorMemory(
            memory_id=old_memory.id,
            tenant_id="tenant-a",
            user_id="user-a",
            embedding=[1.0, 0.0],
        )
    }
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [[1.0, 0.0]]

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        service = MemoryPersistenceService(object(), embedding_service=embedding_service)
        service.conflict_detector.memory_repo = memory_repo
        saved = service.store(
            [new_item],
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
        )

    assert old_memory.valid_to is not None
    assert old_memory.superseded_by_id == new_memory.id
    assert saved[0].supersedes_id == old_memory.id
    memory_repo.update.assert_called_once_with(old_memory)


def test_conflict_detector_explicitly_excludes_new_memory_itself() -> None:
    memory = StructuredMemory(
        id=71,
        tenant_id="tenant-a",
        user_id="user-a",
        memory_type="fact",
        content="用户住在杭州",
        source_event_ids=[uuid4()],
        confidence=0.9,
    )
    embedding_service = Mock()
    detector = ConflictDetector(object(), embedding_service=embedding_service)

    conflicts = detector.detect_conflicts(
        memory,
        "tenant-a",
        "user-a",
        new_embedding=[1.0, 0.0],
        existing_memories=[memory],
        existing_embeddings={memory.id: [1.0, 0.0]},
    )

    assert conflicts == []
    embedding_service.generate_embeddings_batch.assert_not_called()


def test_conflict_detector_excludes_candidates_from_other_agent_ids() -> None:
    default_agent_memory = StructuredMemory(
        id=80,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="default",
        memory_type="profile",
        content="用户的名字是张三",
        source_event_ids=[uuid4()],
        confidence=0.9,
    )
    other_agent_memory = StructuredMemory(
        id=81,
        tenant_id="tenant-a",
        user_id="user-a",
        agent_id="roleplay-agent",
        memory_type="profile",
        content="用户的名字是叶良辰",
        source_event_ids=[uuid4()],
        confidence=0.9,
    )
    embedding_service = Mock()
    detector = ConflictDetector(object(), embedding_service=embedding_service)

    conflicts = detector.detect_conflicts(
        other_agent_memory,
        "tenant-a",
        "user-a",
        new_embedding=[1.0, 0.0],
        existing_memories=[default_agent_memory],
        existing_embeddings={default_agent_memory.id: [1.0, 0.0]},
    )

    assert conflicts == []
    embedding_service.generate_embeddings_batch.assert_not_called()


@pytest.mark.asyncio
async def test_async_path_uses_one_batch_embedding_request() -> None:
    extracted = [
        _extracted("用户住在杭州", "fact", "residence"),
        _extracted("用户喜欢咖啡", "preference", "drink"),
    ]
    memory_repo = Mock()
    memory_repo.get_valid_by_type_async = AsyncMock(return_value=[])

    async def create_async(**kwargs: object) -> StructuredMemory:
        return _created_memory(create_async.next_id, **kwargs)

    create_async.next_id = 70  # type: ignore[attr-defined]

    async def create_with_increment(**kwargs: object) -> StructuredMemory:
        memory = _created_memory(create_async.next_id, **kwargs)
        create_async.next_id += 1  # type: ignore[attr-defined]
        return memory

    memory_repo.create_async = AsyncMock(side_effect=create_with_increment)
    vector_repo = Mock()
    vector_repo.get_by_memory_ids_async = AsyncMock(return_value={})
    vector_repo.batch_create_async = AsyncMock(return_value=[])
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch_async = AsyncMock(
        return_value=[[1.0, 0.0], [0.0, 1.0]]
    )

    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        saved = await MemoryPersistenceService(
            object(), embedding_service=embedding_service
        ).store_async(
            extracted,
            source_event_id=uuid4(),
            tenant_id="tenant-a",
            user_id="user-a",
        )

    assert len(saved) == 2
    embedding_service.generate_embeddings_batch_async.assert_awaited_once_with(
        [item.content for item in extracted]
    )
    vector_repo.batch_create_async.assert_awaited_once()


@pytest.mark.parametrize("async_path", [False, True])
@pytest.mark.asyncio
async def test_explicit_target_versions_fact_despite_attribute_drift(
    async_path: bool,
) -> None:
    old = _created_memory(
        201, memory_id=uuid4(), tenant_id="tenant-a", user_id="user-a",
        agent_id="frontend-chat", memory_type="fact",
        content="我目前在阳台种的是薄荷。",
        structured_data={"attribute": "balcony_plant", "value": "薄荷"},
        source_event_ids=[uuid4()], confidence=0.9,
    )
    extracted = ExtractedMemory(
        memory_type="fact", content="我现在阳台种的是迷迭香。",
        operation="replace", target_memory_id=old.id,
        fact_time_scope="current",
        fact_valid_from=datetime(2026, 9, 23, tzinfo=UTC),
        structured_data={"attribute": "current_plant", "value": "迷迭香"},
    )
    new = _created_memory(
        202, memory_id=uuid4(), tenant_id="tenant-a", user_id="user-a",
        agent_id="frontend-chat", memory_type="fact", content=extracted.content,
        structured_data=extracted.structured_data, source_event_ids=[uuid4()],
        confidence=extracted.confidence,
    )
    memory_repo = Mock()
    memory_repo.get_by_id.return_value = old
    memory_repo.get_by_id_async = AsyncMock(return_value=old)
    memory_repo.get_valid_by_type.return_value = [old]
    memory_repo.get_valid_by_type_async = AsyncMock(return_value=[old])
    memory_repo.create.return_value = new
    memory_repo.create_async = AsyncMock(return_value=new)
    memory_repo.update_async = AsyncMock()
    vector_repo = Mock()
    vector_repo.get_by_memory_ids.return_value = {}
    vector_repo.get_by_memory_ids_async = AsyncMock(return_value={})
    vector_repo.batch_create_async = AsyncMock(return_value=[])
    embedding_service = Mock()
    embedding_service.generate_embeddings_batch.return_value = [[0.0, 1.0], [1.0, 0.0]]
    embedding_service.generate_embeddings_batch_async = AsyncMock(
        return_value=[[0.0, 1.0], [1.0, 0.0]]
    )
    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        service = MemoryPersistenceService(object(), embedding_service=embedding_service)
        service.conflict_detector.memory_repo = memory_repo
        kwargs = dict(source_event_id=uuid4(), tenant_id="tenant-a", user_id="user-a",
                      agent_id="frontend-chat")
        if async_path:
            await service.store_async([extracted], **kwargs)
        else:
            service.store([extracted], **kwargs)
    assert old.valid_to is not None
    assert old.fact_valid_to == extracted.fact_valid_from
    assert old.superseded_by_id == new.id
    assert new.supersedes_id == old.id
    create_call = memory_repo.create_async if async_path else memory_repo.create
    assert create_call.call_args.kwargs["fact_time_scope"] == "current"
    assert create_call.call_args.kwargs["fact_valid_from"] == extracted.fact_valid_from


@pytest.mark.parametrize("async_path", [False, True])
@pytest.mark.asyncio
async def test_cross_scope_target_is_rejected_before_any_write(async_path: bool) -> None:
    target = _created_memory(
        10, memory_id=uuid4(), tenant_id="other-tenant", user_id="user-a",
        agent_id="frontend-chat", memory_type="fact", content="旧事实",
        source_event_ids=[uuid4()], confidence=0.9,
    )
    extracted = ExtractedMemory(
        memory_type="fact", content="新事实", operation="replace",
        target_memory_id=target.id,
    )
    memory_repo = Mock()
    memory_repo.get_by_id.return_value = target
    memory_repo.get_by_id_async = AsyncMock(return_value=target)
    vector_repo = Mock()
    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=vector_repo,
        ),
    ):
        service = MemoryPersistenceService(object(), embedding_service=Mock())
        kwargs = dict(source_event_id=uuid4(), tenant_id="tenant-a", user_id="user-a",
                      agent_id="frontend-chat")
        with pytest.raises(ValueError):
            if async_path:
                await service.store_async([extracted], **kwargs)
            else:
                service.store([extracted], **kwargs)
    memory_repo.create.assert_not_called()
    memory_repo.create_async.assert_not_called()


@pytest.mark.parametrize("async_path", [False, True])
@pytest.mark.asyncio
async def test_retraction_only_records_source_event_for_retry_idempotency(
    async_path: bool,
) -> None:
    previous_event = uuid4()
    retraction_event = uuid4()
    old = _created_memory(
        41, memory_id=uuid4(), tenant_id="tenant-a", user_id="user-a",
        agent_id="frontend-chat", memory_type="fact", content="旧事实",
        source_event_ids=[previous_event], confidence=0.9,
    )
    item = ExtractedMemory(
        memory_type="fact", content="用户撤回旧事实", operation="retract",
        target_memory_id=old.id,
    )
    memory_repo = Mock()
    memory_repo.get_by_id.return_value = old
    memory_repo.get_by_id_async = AsyncMock(return_value=old)
    memory_repo.update_async = AsyncMock()
    with (
        patch(
            "mnemos.core.ingestion.persistence.StructuredMemoryRepository",
            return_value=memory_repo,
        ),
        patch(
            "mnemos.core.ingestion.persistence.VectorMemoryRepository",
            return_value=Mock(),
        ),
    ):
        service = MemoryPersistenceService(object(), embedding_service=Mock())
        kwargs = dict(source_event_id=retraction_event, tenant_id="tenant-a",
                      user_id="user-a", agent_id="frontend-chat")
        if async_path:
            saved = await service.store_async([item], **kwargs)
        else:
            saved = service.store([item], **kwargs)
    assert saved == []
    assert old.valid_to is not None
    assert old.source_event_ids == [previous_event, retraction_event]
    memory_repo.create.assert_not_called()
    memory_repo.create_async.assert_not_called()
