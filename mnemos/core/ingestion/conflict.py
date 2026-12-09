"""Version current memories only through an explicit, scoped target ID.

Text similarity and matching attribute names can find related memories but
cannot establish that a user retracted one of them. The extractor must select
a target from the current memory context before a version link is written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import StructuredMemory
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.utils.embedding import EmbeddingService


class MemoryRelation(str, Enum):
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"
    RELATED = "related"


class ConflictDetector:
    """Validate the selected current version and link it to its replacement."""

    def __init__(
        self,
        session: Session | AsyncSession,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.memory_repo = StructuredMemoryRepository(session)

    @staticmethod
    def _eligible(
        existing: StructuredMemory,
        incoming: StructuredMemory,
        tenant_id: str,
        user_id: str,
    ) -> bool:
        return bool(
            existing.id is not None
            and existing.id != incoming.id
            and existing.tenant_id == tenant_id == incoming.tenant_id
            and existing.user_id == user_id == incoming.user_id
            and existing.agent_id == incoming.agent_id
            and existing.valid_to is None
        )

    @classmethod
    def classify_relation(
        cls,
        existing: StructuredMemory,
        incoming: StructuredMemory,
        *,
        target_memory_id: int | None = None,
    ) -> MemoryRelation:
        if target_memory_id is not None and existing.id == target_memory_id:
            return MemoryRelation.CONFLICT
        # Identical text can refer to different objects or source events. Only
        # the same scoped record is mechanically known to be a duplicate.
        if existing.id is not None and (
            existing.id, existing.tenant_id, existing.user_id, existing.agent_id
        ) == (incoming.id, incoming.tenant_id, incoming.user_id, incoming.agent_id):
            return MemoryRelation.DUPLICATE
        return MemoryRelation.RELATED

    def detect_conflicts(
        self,
        new_memory: StructuredMemory,
        tenant_id: str,
        user_id: str,
        *,
        target_memory_id: int | None = None,
        new_embedding: list[float] | None = None,
        existing_memories: Sequence[StructuredMemory] | None = None,
        existing_embeddings: Mapping[int, list[float]] | None = None,
    ) -> list[StructuredMemory]:
        if target_memory_id is None:
            return []
        candidates = (
            existing_memories
            if existing_memories is not None
            else self.memory_repo.get_valid_by_type(
                tenant_id, user_id, new_memory.memory_type, new_memory.agent_id
            )
        )
        matches = [
            old for old in candidates
            if old.id == target_memory_id
            and self._eligible(old, new_memory, tenant_id, user_id)
        ]
        if len(matches) != 1:
            raise ValueError("更新目标不存在、不在当前作用域或已失效")
        return matches

    async def detect_conflicts_async(
        self,
        new_memory: StructuredMemory,
        tenant_id: str,
        user_id: str,
        *,
        target_memory_id: int | None = None,
        new_embedding: list[float] | None = None,
        existing_memories: Sequence[StructuredMemory] | None = None,
        existing_embeddings: Mapping[int, list[float]] | None = None,
    ) -> list[StructuredMemory]:
        if target_memory_id is None:
            return []
        candidates = (
            existing_memories
            if existing_memories is not None
            else await self.memory_repo.get_valid_by_type_async(
                tenant_id, user_id, new_memory.memory_type, new_memory.agent_id
            )
        )
        matches = [
            old for old in candidates
            if old.id == target_memory_id
            and self._eligible(old, new_memory, tenant_id, user_id)
        ]
        if len(matches) != 1:
            raise ValueError("更新目标不存在、不在当前作用域或已失效")
        return matches

    def resolve_conflict(
        self, old_memory: StructuredMemory, new_memory: StructuredMemory
    ) -> None:
        self._check_version_pair(old_memory, new_memory)
        old_memory.valid_to = datetime.utcnow()
        old_memory.superseded_by_id = new_memory.id
        new_memory.supersedes_id = old_memory.id
        self.memory_repo.update(old_memory)

    async def resolve_conflict_async(
        self, old_memory: StructuredMemory, new_memory: StructuredMemory
    ) -> None:
        self._check_version_pair(old_memory, new_memory)
        old_memory.valid_to = datetime.utcnow()
        old_memory.superseded_by_id = new_memory.id
        new_memory.supersedes_id = old_memory.id
        await self.memory_repo.update_async(old_memory)

    @staticmethod
    def _check_version_pair(
        old_memory: StructuredMemory, new_memory: StructuredMemory
    ) -> None:
        if (
            old_memory.id is None
            or new_memory.id is None
            or old_memory.id == new_memory.id
            or old_memory.tenant_id != new_memory.tenant_id
            or old_memory.user_id != new_memory.user_id
            or old_memory.agent_id != new_memory.agent_id
            or old_memory.valid_to is not None
            or new_memory.supersedes_id is not None
        ):
            raise ValueError("无效的记忆版本关系")
