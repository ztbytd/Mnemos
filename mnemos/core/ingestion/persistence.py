"""Shared persistence pipeline for extracted memories.

The synchronous Celery worker and asynchronous chat path both use this service
so conflict handling, embedding reuse, and L2 promotion cannot drift apart.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from mnemos.config.settings import settings
from mnemos.core.ingestion.conflict import ConflictDetector
from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.references import SemanticDecision, provenance, validate_decision
from mnemos.storage.models import RawEvent, StructuredMemory, VectorMemory
from mnemos.storage.repositories.raw_events import RawEventRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.utils.embedding import (
    EmbeddingService,
    capture_embedding_metrics,
    get_embedding_service,
)


@dataclass(frozen=True)
class MemoryPersistenceMetrics:
    """Measured provider and conflict work for one persistence batch."""

    embedding_ms: float = 0.0
    embedding_request_count: int = 0
    embedding_text_count: int = 0
    conflict_detection_ms: float = 0.0


class MemoryPersistenceService:
    """Persist one extraction batch with a single embedding preparation pass."""

    def __init__(
        self,
        session: Any,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.session = session
        self.memory_repo = StructuredMemoryRepository(session)
        self.vector_repo = VectorMemoryRepository(session)
        self.embedding_service = embedding_service or get_embedding_service()
        self.conflict_detector = ConflictDetector(
            session,
            embedding_service=self.embedding_service,
        )
        self.last_metrics = MemoryPersistenceMetrics()

    @staticmethod
    def _unique_memories(
        memories_by_type: dict[str, list[StructuredMemory]],
    ) -> list[StructuredMemory]:
        by_id: dict[int, StructuredMemory] = {}
        for memories in memories_by_type.values():
            for memory in memories:
                if memory.id is not None:
                    by_id[memory.id] = memory
        return list(by_id.values())

    @staticmethod
    def _embedding_map(
        texts: Sequence[str], embeddings: Sequence[list[float]]
    ) -> dict[str, list[float]]:
        if len(texts) != len(embeddings):
            raise ValueError(
                f"Embedding 批量结果数量不匹配: texts={len(texts)}, embeddings={len(embeddings)}"
            )
        return dict(zip(texts, embeddings, strict=True))

    @staticmethod
    def _stored_embedding_map(
        stored_vectors: dict[int, VectorMemory],
    ) -> dict[int, list[float]]:
        return {
            memory_id: list(vector_memory.embedding)
            for memory_id, vector_memory in stored_vectors.items()
        }

    @staticmethod
    def _validate_target(
        target: StructuredMemory | None,
        *,
        tenant_id: str,
        user_id: str,
        agent_id: str,
    ) -> StructuredMemory:
        if (
            target is None
            or target.tenant_id != tenant_id
            or target.user_id != user_id
            or target.agent_id != agent_id
            or target.valid_to is not None
        ):
            raise ValueError("更新目标不存在、不在当前作用域或已失效")
        return target

    @staticmethod
    def _retract_target(target: StructuredMemory, source_event_ids: Sequence[UUID]) -> None:
        target.valid_to = datetime.utcnow()
        target.source_event_ids = list(dict.fromkeys([
            *(target.source_event_ids or []), *source_event_ids,
        ]))

    @staticmethod
    def _dependency_ids(
        extracted_memories: Sequence[ExtractedMemory],
        current_memories: Sequence[StructuredMemory],
    ) -> list[int]:
        ids = list(dict.fromkeys(
            value for item in extracted_memories for value in item.context_memory_ids
        ))
        available = {memory.id for memory in current_memories}
        if any(value not in available for value in ids):
            raise ValueError("来源依赖不在本次抽取上下文中")
        return ids

    @staticmethod
    def _validate_source_events(
        events: Sequence[RawEvent], dependencies: dict[int, StructuredMemory],
        source_event_id: UUID, tenant_id: str, user_id: str, agent_id: str,
    ) -> None:
        del dependencies  # Validate actual reviewed sources, not unused ancestral sources.
        by_id = {event.event_id: event for event in events}
        source = by_id.get(source_event_id)
        required = {source_event_id, *by_id}
        if source is None or source.created_at is None:
            raise ValueError("当前来源事件不存在或缺少消息时间")
        cutoff = source.created_at.replace(tzinfo=UTC) if source.created_at.tzinfo is None else source.created_at
        for value in required:
            event = by_id.get(value)
            if event is None or (event.tenant_id, event.user_id, event.agent_id) != (tenant_id, user_id, agent_id):
                raise ValueError("来源事件不存在或不在当前作用域")
            timestamp = event.created_at
            if timestamp is None:
                raise ValueError("来源依赖缺少消息时间")
            timestamp = timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp
            if timestamp > cutoff:
                raise ValueError("来源依赖包含当前消息之后的事件")

    @staticmethod
    def _source_ids(
        item: ExtractedMemory, source_event_id: UUID,
        dependencies: dict[int, StructuredMemory],
    ) -> list[UUID]:
        del dependencies
        proof = provenance(item)
        if proof is None:
            raise ValueError("来源交付缺少语义复核")
        decision = SemanticDecision.model_validate(proof["decision"])
        return list(dict.fromkeys([
            source_event_id,
            # Every original actually used by the reviewed decision travels with
            # the fact. Replacement evidence may also establish an omitted entity,
            # even when the model fails to label that second role. This is not
            # inheritance of unused ancestors or all of the extraction context.
            *(quote.event_id for quote in decision.evidence),
        ]))

    @staticmethod
    def _persistable_operations(extracted_memories):
        # The reviewed model decision already defines cancellation and deduplication.
        return list(extracted_memories)

    @staticmethod
    def _review_event_ids(items, source_event_id):
        ids = [source_event_id]
        for item in items:
            proof = provenance(item)
            if proof is None:
                raise ValueError("未完成语义复核的草稿不得写入")
            decision = SemanticDecision.model_validate(proof.get("decision"))
            ids.extend(quote.event_id for quote in decision.evidence)
        return list(dict.fromkeys(ids))

    def store(
        self,
        extracted_memories: Sequence[ExtractedMemory],
        *,
        source_event_id: UUID,
        tenant_id: str,
        user_id: str,
        agent_id: str = "default",
        current_memories: Sequence[StructuredMemory] = (),
    ) -> list[StructuredMemory]:
        """Synchronously persist an extraction batch."""
        self.last_metrics = MemoryPersistenceMetrics()
        if not extracted_memories:
            return []

        dependencies = {
            value: self._validate_target(
                self.memory_repo.get_by_id(value),
                tenant_id=tenant_id, user_id=user_id, agent_id=agent_id,
            )
            for value in self._dependency_ids(extracted_memories, current_memories)
        }
        event_ids = self._review_event_ids(extracted_memories, source_event_id)
        if any(not memory.source_event_ids for memory in dependencies.values()):
            raise ValueError("来源依赖缺少原始事件")
        events = RawEventRepository(self.session).get_by_event_ids(event_ids)
        self._validate_source_events(events, dependencies, source_event_id, tenant_id, user_id, agent_id)
        source = next(event for event in events if event.event_id == source_event_id)
        for item in extracted_memories:
            validate_decision(item, source, current_memories, events)

        targets: dict[int, StructuredMemory] = {}
        for item in extracted_memories:
            if item.target_memory_id is not None:
                if item.target_memory_id in targets:
                    raise ValueError("同一事件不能多次更新同一目标记忆")
                targets[item.target_memory_id] = self._validate_target(
                    self.memory_repo.get_by_id(item.target_memory_id),
                    tenant_id=tenant_id, user_id=user_id, agent_id=agent_id,
                )
        operations = self._persistable_operations(extracted_memories)
        persistable = [item for item in operations if item.operation != "retract"]
        if not persistable:
            for item in operations:
                target = targets[item.target_memory_id]
                self._retract_target(target, self._source_ids(item, source_event_id, dependencies))
                self.memory_repo.update(target)
            return []

        historical_by_type = {
            memory_type: self.memory_repo.get_valid_by_type(
                tenant_id=tenant_id,
                user_id=user_id,
                memory_type=memory_type,
                agent_id=agent_id,
            )
            for memory_type in dict.fromkeys(item.memory_type for item in persistable)
        }
        historical = self._unique_memories(historical_by_type)
        historical_ids = [memory.id for memory in historical if memory.id is not None]
        stored_vectors = self.vector_repo.get_by_memory_ids(historical_ids)
        embeddings_by_id = self._stored_embedding_map(stored_vectors)

        texts_to_embed = list(
            dict.fromkeys(
                [item.content for item in persistable]
                + [memory.content for memory in historical if memory.id not in embeddings_by_id]
            )
        )
        with capture_embedding_metrics() as embedding_metrics:
            try:
                embeddings_by_text = self._embedding_map(
                    texts_to_embed,
                    self.embedding_service.generate_embeddings_batch(texts_to_embed),
                )
            finally:
                self.last_metrics = MemoryPersistenceMetrics(
                    embedding_ms=round(embedding_metrics.duration_ms, 2),
                    embedding_request_count=embedding_metrics.request_count,
                    embedding_text_count=embedding_metrics.text_count,
                )
        for memory in historical:
            if memory.id is not None and memory.id not in embeddings_by_id:
                embeddings_by_id[memory.id] = embeddings_by_text[memory.content]

        conflict_detection_ms = 0.0
        saved: list[StructuredMemory] = []
        for extracted in operations:
            if extracted.operation == "retract":
                old = targets[extracted.target_memory_id]
                self._retract_target(old, self._source_ids(extracted, source_event_id, dependencies))
                self.memory_repo.update(old)
                continue
            memory = self.memory_repo.create(
                memory_id=uuid4(),
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                memory_type=extracted.memory_type,
                content=extracted.content,
                structured_data=extracted.structured_data,
                source_event_ids=self._source_ids(extracted, source_event_id, dependencies),
                confidence=extracted.confidence,
                fact_time_scope=extracted.fact_time_scope,
                fact_valid_from=extracted.fact_valid_from,
                fact_valid_to=extracted.fact_valid_to,
                assertion_status=extracted.assertion_status,
                event_time_from=extracted.event_time_from,
                event_time_to=extracted.event_time_to,
            )
            new_embedding = embeddings_by_text[memory.content]
            conflict_started_at = perf_counter()
            try:
                conflicts = self.conflict_detector.detect_conflicts(
                    new_memory=memory,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    target_memory_id=extracted.target_memory_id,
                    existing_memories=(
                        [targets[extracted.target_memory_id]]
                        if extracted.target_memory_id is not None else []
                    ),
                )
                for old_memory in conflicts:
                    if extracted.fact_valid_from is not None:
                        old_memory.fact_valid_to = extracted.fact_valid_from
                    self.conflict_detector.resolve_conflict(old_memory, memory)
            finally:
                conflict_detection_ms += (
                    perf_counter() - conflict_started_at
                ) * 1000
                self.last_metrics = MemoryPersistenceMetrics(
                    embedding_ms=round(embedding_metrics.duration_ms, 2),
                    embedding_request_count=embedding_metrics.request_count,
                    embedding_text_count=embedding_metrics.text_count,
                    conflict_detection_ms=round(conflict_detection_ms, 2),
                )

            embeddings_by_id[memory.id] = new_embedding
            historical_by_type[memory.memory_type].append(memory)
            saved.append(memory)

        vector_payloads = [
            (memory.id, tenant_id, user_id, embeddings_by_id[memory.id])
            for memory in saved
            if memory.recall_weight >= settings.promotion_threshold
        ]
        vector_payloads.extend(
            (
                memory.id,
                tenant_id,
                user_id,
                embeddings_by_text[memory.content],
            )
            for memory in historical
            if memory.id not in stored_vectors
            and memory.valid_to is None
            and memory.recall_weight >= settings.promotion_threshold
        )
        self.vector_repo.batch_create(vector_payloads)
        return saved

    async def store_async(
        self,
        extracted_memories: Sequence[ExtractedMemory],
        *,
        source_event_id: UUID,
        tenant_id: str,
        user_id: str,
        agent_id: str = "default",
        current_memories: Sequence[StructuredMemory] = (),
    ) -> list[StructuredMemory]:
        """Asynchronously persist an extraction batch."""
        self.last_metrics = MemoryPersistenceMetrics()
        if not extracted_memories:
            return []

        dependencies: dict[int, StructuredMemory] = {}
        for value in self._dependency_ids(extracted_memories, current_memories):
            dependencies[value] = self._validate_target(
                await self.memory_repo.get_by_id_async(value),
                tenant_id=tenant_id, user_id=user_id, agent_id=agent_id,
            )
        event_ids = self._review_event_ids(extracted_memories, source_event_id)
        if any(not memory.source_event_ids for memory in dependencies.values()):
            raise ValueError("来源依赖缺少原始事件")
        events = await RawEventRepository(self.session).get_by_event_ids_async(event_ids)
        self._validate_source_events(events, dependencies, source_event_id, tenant_id, user_id, agent_id)
        source = next(event for event in events if event.event_id == source_event_id)
        for item in extracted_memories:
            validate_decision(item, source, current_memories, events)

        targets: dict[int, StructuredMemory] = {}
        for item in extracted_memories:
            if item.target_memory_id is not None:
                if item.target_memory_id in targets:
                    raise ValueError("同一事件不能多次更新同一目标记忆")
                targets[item.target_memory_id] = self._validate_target(
                    await self.memory_repo.get_by_id_async(item.target_memory_id),
                    tenant_id=tenant_id, user_id=user_id, agent_id=agent_id,
                )
        operations = self._persistable_operations(extracted_memories)
        persistable = [item for item in operations if item.operation != "retract"]
        if not persistable:
            for item in operations:
                target = targets[item.target_memory_id]
                self._retract_target(target, self._source_ids(item, source_event_id, dependencies))
                await self.memory_repo.update_async(target)
            return []

        historical_by_type: dict[str, list[StructuredMemory]] = {}
        for memory_type in dict.fromkeys(item.memory_type for item in persistable):
            historical_by_type[memory_type] = await self.memory_repo.get_valid_by_type_async(
                tenant_id=tenant_id,
                user_id=user_id,
                memory_type=memory_type,
                agent_id=agent_id,
            )

        historical = self._unique_memories(historical_by_type)
        historical_ids = [memory.id for memory in historical if memory.id is not None]
        stored_vectors = await self.vector_repo.get_by_memory_ids_async(historical_ids)
        embeddings_by_id = self._stored_embedding_map(stored_vectors)

        texts_to_embed = list(
            dict.fromkeys(
                [item.content for item in persistable]
                + [memory.content for memory in historical if memory.id not in embeddings_by_id]
            )
        )
        with capture_embedding_metrics() as embedding_metrics:
            try:
                embeddings_by_text = self._embedding_map(
                    texts_to_embed,
                    await self.embedding_service.generate_embeddings_batch_async(
                        texts_to_embed
                    ),
                )
            finally:
                self.last_metrics = MemoryPersistenceMetrics(
                    embedding_ms=round(embedding_metrics.duration_ms, 2),
                    embedding_request_count=embedding_metrics.request_count,
                    embedding_text_count=embedding_metrics.text_count,
                )
        for memory in historical:
            if memory.id is not None and memory.id not in embeddings_by_id:
                embeddings_by_id[memory.id] = embeddings_by_text[memory.content]

        conflict_detection_ms = 0.0
        saved: list[StructuredMemory] = []
        for extracted in operations:
            if extracted.operation == "retract":
                old = targets[extracted.target_memory_id]
                self._retract_target(old, self._source_ids(extracted, source_event_id, dependencies))
                await self.memory_repo.update_async(old)
                continue
            memory = await self.memory_repo.create_async(
                memory_id=uuid4(),
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                memory_type=extracted.memory_type,
                content=extracted.content,
                structured_data=extracted.structured_data,
                source_event_ids=self._source_ids(extracted, source_event_id, dependencies),
                confidence=extracted.confidence,
                fact_time_scope=extracted.fact_time_scope,
                fact_valid_from=extracted.fact_valid_from,
                fact_valid_to=extracted.fact_valid_to,
                assertion_status=extracted.assertion_status,
                event_time_from=extracted.event_time_from,
                event_time_to=extracted.event_time_to,
            )
            new_embedding = embeddings_by_text[memory.content]
            conflict_started_at = perf_counter()
            try:
                conflicts = await self.conflict_detector.detect_conflicts_async(
                    new_memory=memory,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    target_memory_id=extracted.target_memory_id,
                    existing_memories=(
                        [targets[extracted.target_memory_id]]
                        if extracted.target_memory_id is not None else []
                    ),
                )
                for old_memory in conflicts:
                    if extracted.fact_valid_from is not None:
                        old_memory.fact_valid_to = extracted.fact_valid_from
                    await self.conflict_detector.resolve_conflict_async(
                        old_memory,
                        memory,
                    )
            finally:
                conflict_detection_ms += (
                    perf_counter() - conflict_started_at
                ) * 1000
                self.last_metrics = MemoryPersistenceMetrics(
                    embedding_ms=round(embedding_metrics.duration_ms, 2),
                    embedding_request_count=embedding_metrics.request_count,
                    embedding_text_count=embedding_metrics.text_count,
                    conflict_detection_ms=round(conflict_detection_ms, 2),
                )

            embeddings_by_id[memory.id] = new_embedding
            historical_by_type[memory.memory_type].append(memory)
            saved.append(memory)

        vector_payloads = [
            (memory.id, tenant_id, user_id, embeddings_by_id[memory.id])
            for memory in saved
            if memory.recall_weight >= settings.promotion_threshold
        ]
        vector_payloads.extend(
            (
                memory.id,
                tenant_id,
                user_id,
                embeddings_by_text[memory.content],
            )
            for memory in historical
            if memory.id not in stored_vectors
            and memory.valid_to is None
            and memory.recall_weight >= settings.promotion_threshold
        )
        await self.vector_repo.batch_create_async(vector_payloads)
        return saved
