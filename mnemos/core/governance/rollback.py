"""记忆回滚服务 - RollbackService

体现 Mnemos "可回滚" 创新点的核心:
- rollback_supersede: 撤销一次"取代"操作 —— 让被取代的旧记忆重新生效,
  同时把取代它的新记忆标记失效 (而非物理删除,契合"失效不删除"哲学,
  回滚动作本身也进入可审计链路)。
- invalidate: 人工手动失效一条记忆 (治理面板"标记失效")。
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from mnemos.storage.models import GovernanceAudit, StructuredMemory
from mnemos.storage.repositories.raw_events import RawEventRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.config.settings import settings
from mnemos.utils.embedding import get_embedding_service

logger = logging.getLogger(__name__)


@dataclass
class RollbackResult:
    """回滚结果快照"""

    restored: StructuredMemory  # 重新生效的旧记忆
    invalidated: StructuredMemory  # 被失效的新记忆


@dataclass
class CorrectionResult:
    """Result of an evidence-preserving manual correction."""

    corrected: StructuredMemory
    invalidated: StructuredMemory
    vector_indexed: bool


class RollbackService:
    """记忆回滚 / 手动失效服务"""

    def __init__(self, session: Any) -> None:
        """初始化

        Args:
            session: 异步数据库会话 (AsyncSession)
        """
        self.session = session
        self.repo = StructuredMemoryRepository(session)

    @staticmethod
    def _snapshot(memory: StructuredMemory) -> dict[str, Any]:
        """Create a JSON-serializable state snapshot for the audit trail."""
        return {
            "id": memory.id,
            "memory_id": str(memory.memory_id),
            "agent_id": memory.agent_id,
            "valid_from": memory.valid_from.isoformat() if memory.valid_from else None,
            "valid_to": memory.valid_to.isoformat() if memory.valid_to else None,
            "supersedes_id": memory.supersedes_id,
            "superseded_by_id": memory.superseded_by_id,
            "content": memory.content,
        }

    def _record_audit(
        self,
        *,
        memory: StructuredMemory,
        action: str,
        operator: Optional[str],
        reason: Optional[str],
        before_state: dict[str, Any],
        after_state: dict[str, Any],
    ) -> None:
        self.session.add(
            GovernanceAudit(
                tenant_id=memory.tenant_id,
                user_id=memory.user_id,
                memory_id=memory.id,
                action=action,
                operator=operator,
                reason=reason,
                before_state=before_state,
                after_state=after_state,
            )
        )

    async def rollback_supersede_async(
        self, memory_id: int, operator: Optional[str] = None
    ) -> RollbackResult:
        """撤销一次取代操作

        Args:
            memory_id: 被取代的旧记忆主键 ID (superseded_by_id 非空)
            operator: 操作者 (审计用, 当前仅记日志)

        Returns:
            RollbackResult: (恢复生效的旧记忆, 被失效的新记忆)

        Raises:
            ValueError: 记忆不存在 / 未被取代 / 链条中间节点不可安全回滚
        """
        old = await self.repo.get_by_id_async(memory_id)
        if old is None:
            raise ValueError(f"记忆不存在: id={memory_id}")
        if old.superseded_by_id is None:
            raise ValueError("该记忆未被取代,无需回滚")

        new = await self.repo.get_by_id_async(old.superseded_by_id)
        if new is None:
            raise ValueError("取代关系损坏: 找不到取代它的记忆")
        if new.superseded_by_id is not None:
            # 取代它的记忆又被更新的记忆取代 -> 处于链条中间, 回滚会破坏链路
            raise ValueError("取代它的记忆已被更新的记忆取代,不能安全回滚链条中间节点")

        before_state = {
            "restored": self._snapshot(old),
            "invalidated": self._snapshot(new),
        }

        now = datetime.utcnow()

        # 恢复旧记忆: 重新生效, 断开被取代指针
        old.valid_to = None
        old.superseded_by_id = None

        # 失效新记忆: 标记失效而非删除, 断开取代指针
        new.valid_to = now
        new.supersedes_id = None

        # 单事务内 flush 两条 (update_async 会刷新同 session 全部脏对象)
        await self.repo.update_async(old)

        self._record_audit(
            memory=old,
            action="rollback_supersede",
            operator=operator,
            reason="撤销记忆取代关系",
            before_state=before_state,
            after_state={
                "restored": self._snapshot(old),
                "invalidated": self._snapshot(new),
            },
        )
        await self.session.flush()

        logger.info(
            f"Rollback supersede: restored id={old.id}, invalidated id={new.id}, "
            f"operator={operator}"
        )
        return RollbackResult(restored=old, invalidated=new)

    async def invalidate_async(
        self,
        memory_id: int,
        reason: Optional[str] = None,
        operator: Optional[str] = None,
    ) -> StructuredMemory:
        """人工手动失效一条记忆

        Args:
            memory_id: 记忆主键 ID
            reason: 失效原因 (审计用, 当前仅记日志)
            operator: 操作者 (审计用, 当前仅记日志)

        Returns:
            StructuredMemory: 已失效的记忆

        Raises:
            ValueError: 记忆不存在 / 已失效
        """
        memory = await self.repo.get_by_id_async(memory_id)
        if memory is None:
            raise ValueError(f"记忆不存在: id={memory_id}")
        if memory.valid_to is not None:
            raise ValueError("记忆已处于失效状态")

        before_state = self._snapshot(memory)

        await self.repo.mark_invalid_async(memory_id)
        # 重新查询以拿到更新后的 valid_to
        memory = await self.repo.get_by_id_async(memory_id)

        self._record_audit(
            memory=memory,
            action="manual_invalidate",
            operator=operator,
            reason=reason,
            before_state=before_state,
            after_state=self._snapshot(memory),
        )
        await self.session.flush()

        logger.info(
            f"Manual invalidate: id={memory_id}, reason={reason}, operator={operator}"
        )
        return memory  # type: ignore[return-value]

    async def correct_async(
        self,
        memory_id: int,
        *,
        content: str,
        memory_type: Optional[str] = None,
        structured_data: Optional[dict[str, Any]] = None,
        confidence: float = 1.0,
        reason: Optional[str] = None,
        operator: Optional[str] = None,
    ) -> CorrectionResult:
        """Create a new authoritative version instead of editing history.

        The operator's correction is written to L0 as a governance event.  The
        new L1 record cites both the original sources and that correction event,
        so the complete reason and original evidence remain inspectable.
        """
        normalized_content = content.strip()
        if not normalized_content:
            raise ValueError("修正后的记忆内容不能为空")

        old = await self.repo.get_by_id_async(memory_id)
        if old is None:
            raise ValueError(f"记忆不存在: id={memory_id}")
        if old.valid_to is not None or old.superseded_by_id is not None:
            raise ValueError("只能修正当前生效且未被取代的记忆")
        if normalized_content == old.content.strip() and (
            memory_type is None or memory_type == old.memory_type
        ):
            raise ValueError("修正内容与当前记忆相同")

        before_state = self._snapshot(old)
        correction_event = await RawEventRepository(self.session).create_async(
            event_id=uuid4(),
            tenant_id=old.tenant_id,
            user_id=old.user_id,
            agent_id=old.agent_id,
            event_type="system",
            content={
                "role": "admin",
                "text": normalized_content,
                "action": "manual_memory_correction",
                "original_memory_id": str(old.memory_id),
                "reason": reason,
            },
            metadata={
                "governance": True,
                "operator": operator,
            },
        )

        source_ids = list(dict.fromkeys([*old.source_event_ids, correction_event.event_id]))
        corrected = await self.repo.create_async(
            memory_id=uuid4(),
            tenant_id=old.tenant_id,
            user_id=old.user_id,
            agent_id=old.agent_id,
            memory_type=memory_type or old.memory_type,
            content=normalized_content,
            structured_data=structured_data if structured_data is not None else old.structured_data,
            source_event_ids=source_ids,
            confidence=confidence,
            supersedes_id=old.id,
        )

        old.valid_to = datetime.utcnow()
        old.superseded_by_id = corrected.id
        await self.repo.update_async(old)

        vector_indexed = False
        if settings.model_provider("embedding")[2] and corrected.recall_weight >= settings.promotion_threshold:
            try:
                embedding = await get_embedding_service().generate_embedding_async(
                    corrected.content
                )
                await VectorMemoryRepository(self.session).create_async(
                    memory_id=corrected.id,
                    tenant_id=corrected.tenant_id,
                    user_id=corrected.user_id,
                    embedding=embedding,
                )
                vector_indexed = True
            except Exception:
                # 人工治理是权威业务操作，向量供应商异常不能让修正回滚。
                # 新版本仍可通过关键词召回；审计记录会明确 vector_indexed=false。
                logger.warning(
                    "Vector indexing failed for corrected memory id=%s",
                    corrected.id,
                    exc_info=True,
                )

        self._record_audit(
            memory=old,
            action="manual_correct",
            operator=operator,
            reason=reason,
            before_state=before_state,
            after_state={
                "invalidated": self._snapshot(old),
                "corrected": self._snapshot(corrected),
                "correction_event_id": str(correction_event.event_id),
                "vector_indexed": vector_indexed,
            },
        )
        await self.session.flush()
        logger.info(
            "Manual correction: old_id=%s, corrected_id=%s, operator=%s",
            old.id,
            corrected.id,
            operator,
        )
        return CorrectionResult(
            corrected=corrected,
            invalidated=old,
            vector_indexed=vector_indexed,
        )
