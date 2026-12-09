"""StructuredMemoryRepository - L1 结构化记忆存储层

提供结构化记忆的 CRUD 操作:
- 时效查询 (有效/失效记忆)
- 冲突管理 (失效标记)
- 召回统计更新
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, and_, or_, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import StructuredMemory


class StructuredMemoryRepository:
    """L1 结构化记忆存储 Repository

    设计原则:
    - 支持时效管理 (valid_from/valid_to)
    - 支持冲突链路追溯
    - 支持召回统计更新
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    async def create_async(
        self,
        memory_id: UUID,
        tenant_id: str,
        user_id: str,
        memory_type: str,
        content: str,
        source_event_ids: List[UUID],
        agent_id: str = "default",
        structured_data: Optional[Dict[str, Any]] = None,
        confidence: float = 0.8,
        fact_time_scope: Optional[str] = None,
        fact_valid_from: Optional[datetime] = None,
        fact_valid_to: Optional[datetime] = None,
        assertion_status: Optional[str] = None,
        event_time_from: Optional[datetime] = None,
        event_time_to: Optional[datetime] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        supersedes_id: Optional[int] = None,
    ) -> StructuredMemory:
        """异步创建结构化记忆

        Args:
            memory_id: 记忆唯一标识
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型 (fact, preference, event, profile, goal)
            content: 记忆文本内容
            source_event_ids: 来源事件 ID 列表
            structured_data: 结构化数据 (可选)
            confidence: 置信度 [0, 1]
            valid_from: 生效时间 (默认当前时间)
            valid_to: 失效时间 (可选)
            supersedes_id: 替代的旧记忆 ID (可选)

        Returns:
            StructuredMemory: 创建的记忆对象
        """
        memory = StructuredMemory(
            memory_id=memory_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            memory_type=memory_type,
            content=content,
            structured_data=structured_data,
            source_event_ids=source_event_ids,
            confidence=confidence,
            fact_time_scope=fact_time_scope,
            fact_valid_from=fact_valid_from,
            fact_valid_to=fact_valid_to,
            assertion_status=assertion_status,
            event_time_from=event_time_from,
            event_time_to=event_time_to,
            valid_from=valid_from or datetime.utcnow(),
            valid_to=valid_to,
            supersedes_id=supersedes_id,
        )

        session = self.session  # type: ignore
        session.add(memory)
        await session.flush()
        await session.refresh(memory)
        return memory

    def create(
        self,
        memory_id: UUID,
        tenant_id: str,
        user_id: str,
        memory_type: str,
        content: str,
        source_event_ids: List[UUID],
        agent_id: str = "default",
        structured_data: Optional[Dict[str, Any]] = None,
        confidence: float = 0.8,
        fact_time_scope: Optional[str] = None,
        fact_valid_from: Optional[datetime] = None,
        fact_valid_to: Optional[datetime] = None,
        assertion_status: Optional[str] = None,
        event_time_from: Optional[datetime] = None,
        event_time_to: Optional[datetime] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        supersedes_id: Optional[int] = None,
    ) -> StructuredMemory:
        """同步创建结构化记忆

        Args:
            memory_id: 记忆唯一标识
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型 (fact, preference, event, profile, goal)
            content: 记忆文本内容
            source_event_ids: 来源事件 ID 列表
            structured_data: 结构化数据 (可选)
            confidence: 置信度 [0, 1]
            valid_from: 生效时间 (默认当前时间)
            valid_to: 失效时间 (可选)
            supersedes_id: 替代的旧记忆 ID (可选)

        Returns:
            StructuredMemory: 创建的记忆对象
        """
        memory = StructuredMemory(
            memory_id=memory_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            memory_type=memory_type,
            content=content,
            structured_data=structured_data,
            source_event_ids=source_event_ids,
            confidence=confidence,
            fact_time_scope=fact_time_scope,
            fact_valid_from=fact_valid_from,
            fact_valid_to=fact_valid_to,
            assertion_status=assertion_status,
            event_time_from=event_time_from,
            event_time_to=event_time_to,
            valid_from=valid_from or datetime.utcnow(),
            valid_to=valid_to,
            supersedes_id=supersedes_id,
        )

        session = self.session  # type: ignore
        session.add(memory)
        session.flush()
        session.refresh(memory)
        return memory

    async def get_by_memory_id_async(self, memory_id: UUID) -> Optional[StructuredMemory]:
        """异步根据 memory_id 查询记忆

        Args:
            memory_id: 记忆唯一标识

        Returns:
            Optional[StructuredMemory]: 记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(StructuredMemory.memory_id == memory_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_memory_id(self, memory_id: UUID) -> Optional[StructuredMemory]:
        """同步根据 memory_id 查询记忆

        Args:
            memory_id: 记忆唯一标识

        Returns:
            Optional[StructuredMemory]: 记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(StructuredMemory.memory_id == memory_id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def exists_for_source_event_async(self, event_id: UUID) -> bool:
        """Return whether an event has already produced a structured memory."""
        session = self.session  # type: ignore
        stmt = (
            select(StructuredMemory.id)
            .where(StructuredMemory.source_event_ids.contains([event_id]))
            .limit(1)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none() is not None

    def exists_for_source_event(self, event_id: UUID) -> bool:
        """Return whether an event has already produced a structured memory."""
        session = self.session  # type: ignore
        stmt = (
            select(StructuredMemory.id)
            .where(StructuredMemory.source_event_ids.contains([event_id]))
            .limit(1)
        )
        result = session.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def get_by_source_event_async(
        self,
        event_id: UUID,
        tenant_id: str,
        user_id: str,
    ) -> List[StructuredMemory]:
        """Return all memories produced from one tenant-scoped source event."""
        session = self.session  # type: ignore
        stmt = (
            select(StructuredMemory)
            .where(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.source_event_ids.contains([event_id]),
            )
            .order_by(StructuredMemory.id.asc())
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_by_source_event(
        self,
        event_id: UUID,
        tenant_id: str,
        user_id: str,
    ) -> List[StructuredMemory]:
        """Return all memories produced from one tenant-scoped source event."""
        session = self.session  # type: ignore
        stmt = (
            select(StructuredMemory)
            .where(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.source_event_ids.contains([event_id]),
            )
            .order_by(StructuredMemory.id.asc())
        )
        result = session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_id_async(self, id: int) -> Optional[StructuredMemory]:
        """异步根据主键 ID 查询记忆

        Args:
            id: 主键 ID

        Returns:
            Optional[StructuredMemory]: 记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(StructuredMemory.id == id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_id(self, id: int) -> Optional[StructuredMemory]:
        """同步根据主键 ID 查询记忆

        Args:
            id: 主键 ID

        Returns:
            Optional[StructuredMemory]: 记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(StructuredMemory.id == id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_valid_memories_async(
        self,
        tenant_id: str,
        user_id: str,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        min_confidence: float = 0.0,
        agent_id: str = "default",
    ) -> List[StructuredMemory]:
        """异步查询有效记忆 (valid_to IS NULL)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量
            min_confidence: 最低置信度

        Returns:
            List[StructuredMemory]: 有效记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.agent_id == agent_id,
                StructuredMemory.valid_to.is_(None),
                StructuredMemory.confidence >= min_confidence,
            )
        )

        if memory_type:
            stmt = stmt.where(StructuredMemory.memory_type == memory_type)

        stmt = stmt.order_by(StructuredMemory.created_at.desc()).limit(limit).offset(offset)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_valid_memories(
        self,
        tenant_id: str,
        user_id: str,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        min_confidence: float = 0.0,
        agent_id: str = "default",
    ) -> List[StructuredMemory]:
        """同步查询有效记忆 (valid_to IS NULL)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量
            min_confidence: 最低置信度

        Returns:
            List[StructuredMemory]: 有效记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.agent_id == agent_id,
                StructuredMemory.valid_to.is_(None),
                StructuredMemory.confidence >= min_confidence,
            )
        )

        if memory_type:
            stmt = stmt.where(StructuredMemory.memory_type == memory_type)

        stmt = stmt.order_by(StructuredMemory.created_at.desc()).limit(limit).offset(offset)

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def get_valid_by_type_async(
        self,
        tenant_id: str,
        user_id: str,
        memory_type: str,
        agent_id: str = "default",
    ) -> List[StructuredMemory]:
        """异步查询某类型的全部有效记忆 (valid_to IS NULL)

        供冲突检测遍历使用,不分页。

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型

        Returns:
            List[StructuredMemory]: 该类型的有效记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.agent_id == agent_id,
                StructuredMemory.memory_type == memory_type,
                StructuredMemory.valid_to.is_(None),
            )
        ).order_by(StructuredMemory.created_at.desc())

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_valid_by_type(
        self,
        tenant_id: str,
        user_id: str,
        memory_type: str,
        agent_id: str = "default",
    ) -> List[StructuredMemory]:
        """同步查询某类型的全部有效记忆 (valid_to IS NULL)

        供冲突检测遍历使用,不分页。

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            memory_type: 记忆类型

        Returns:
            List[StructuredMemory]: 该类型的有效记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.agent_id == agent_id,
                StructuredMemory.memory_type == memory_type,
                StructuredMemory.valid_to.is_(None),
            )
        ).order_by(StructuredMemory.created_at.desc())

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def get_memories_in_time_range_async(
        self,
        tenant_id: str,
        user_id: str,
        start_time: datetime,
        end_time: datetime,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[StructuredMemory]:
        """异步查询时间范围内的记忆

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            start_time: 起始时间
            end_time: 结束时间
            memory_type: 记忆类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[StructuredMemory]: 记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.valid_from >= start_time,
                or_(
                    StructuredMemory.valid_to.is_(None),
                    StructuredMemory.valid_to <= end_time,
                ),
            )
        )

        if memory_type:
            stmt = stmt.where(StructuredMemory.memory_type == memory_type)

        stmt = stmt.order_by(StructuredMemory.valid_from.desc()).limit(limit).offset(offset)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_memories_in_time_range(
        self,
        tenant_id: str,
        user_id: str,
        start_time: datetime,
        end_time: datetime,
        memory_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[StructuredMemory]:
        """同步查询时间范围内的记忆

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            start_time: 起始时间
            end_time: 结束时间
            memory_type: 记忆类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[StructuredMemory]: 记忆列表
        """
        session = self.session  # type: ignore
        stmt = select(StructuredMemory).where(
            and_(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.user_id == user_id,
                StructuredMemory.valid_from >= start_time,
                or_(
                    StructuredMemory.valid_to.is_(None),
                    StructuredMemory.valid_to <= end_time,
                ),
            )
        )

        if memory_type:
            stmt = stmt.where(StructuredMemory.memory_type == memory_type)

        stmt = stmt.order_by(StructuredMemory.valid_from.desc()).limit(limit).offset(offset)

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def mark_invalid_async(self, memory_id: int, valid_to: Optional[datetime] = None) -> None:
        """异步标记记忆失效

        Args:
            memory_id: 记忆主键 ID
            valid_to: 失效时间 (默认当前时间)
        """
        memory = await self.get_by_id_async(memory_id)
        if memory:
            memory.valid_to = valid_to or datetime.utcnow()
            session = self.session  # type: ignore
            await session.flush()

    def mark_invalid(self, memory_id: int, valid_to: Optional[datetime] = None) -> None:
        """同步标记记忆失效

        Args:
            memory_id: 记忆主键 ID
            valid_to: 失效时间 (默认当前时间)
        """
        memory = self.get_by_id(memory_id)
        if memory:
            memory.valid_to = valid_to or datetime.utcnow()
            session = self.session  # type: ignore
            session.flush()

    async def update_async(self, memory: StructuredMemory) -> None:
        """异步持久化已修改的记忆对象

        对象已 attach 到当前 session (通常由 get_* 查出),只需 flush
        即可把脏字段刷入数据库。会一并刷新同一 session 内其他脏对象。

        Args:
            memory: 已修改字段的记忆对象
        """
        session = self.session  # type: ignore
        session.add(memory)
        await session.flush()

    def update(self, memory: StructuredMemory) -> None:
        """同步持久化已修改的记忆对象

        对象已 attach 到当前 session (通常由 get_* 查出),只需 flush
        即可把脏字段刷入数据库。会一并刷新同一 session 内其他脏对象。

        Args:
            memory: 已修改字段的记忆对象
        """
        session = self.session  # type: ignore
        session.add(memory)
        session.flush()

    async def update_recall_stats_async(self, memory_id: int) -> None:
        """异步更新召回统计

        Args:
            memory_id: 记忆主键 ID
        """
        memory = await self.get_by_id_async(memory_id)
        if memory:
            memory.recall_count += 1
            memory.last_recalled_at = datetime.utcnow()
            session = self.session  # type: ignore
            await session.flush()

    def update_recall_stats(self, memory_id: int) -> None:
        """同步更新召回统计

        Args:
            memory_id: 记忆主键 ID
        """
        memory = self.get_by_id(memory_id)
        if memory:
            memory.recall_count += 1
            memory.last_recalled_at = datetime.utcnow()
            session = self.session  # type: ignore
            session.flush()

    async def get_conflict_chain_async(self, memory_id: int) -> List[StructuredMemory]:
        """异步获取冲突链路 (递归查询)

        Args:
            memory_id: 记忆主键 ID

        Returns:
            List[StructuredMemory]: 冲突链路 (从旧到新)
        """
        chain = []
        current = await self.get_by_id_async(memory_id)

        if not current:
            return chain

        # 向前追溯 (找到最早的记忆)
        while current.supersedes_id:
            prev = await self.get_by_id_async(current.supersedes_id)
            if not prev:
                break
            chain.insert(0, prev)
            current = prev

        # 当前记忆
        current = await self.get_by_id_async(memory_id)
        if current:
            chain.append(current)

        # 向后追溯 (找到最新的记忆)
        while current and current.superseded_by_id:
            next_mem = await self.get_by_id_async(current.superseded_by_id)
            if not next_mem:
                break
            chain.append(next_mem)
            current = next_mem

        return chain

    def get_conflict_chain(self, memory_id: int) -> List[StructuredMemory]:
        """同步获取冲突链路 (递归查询)

        Args:
            memory_id: 记忆主键 ID

        Returns:
            List[StructuredMemory]: 冲突链路 (从旧到新)
        """
        chain = []
        current = self.get_by_id(memory_id)

        if not current:
            return chain

        # 向前追溯 (找到最早的记忆)
        while current.supersedes_id:
            prev = self.get_by_id(current.supersedes_id)
            if not prev:
                break
            chain.insert(0, prev)
            current = prev

        # 当前记忆
        current = self.get_by_id(memory_id)
        if current:
            chain.append(current)

        # 向后追溯 (找到最新的记忆)
        while current and current.superseded_by_id:
            next_mem = self.get_by_id(current.superseded_by_id)
            if not next_mem:
                break
            chain.append(next_mem)
            current = next_mem

        return chain

    # ------------------------------------------------------------------
    # 治理面板支持: 列表 (含失效) / 计数 / 统计
    # ------------------------------------------------------------------

    def _memory_filter_conditions(
        self,
        tenant_id: str,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        status: Optional[str] = None,
        min_confidence: float = 0.0,
        q: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> list:
        """构造记忆过滤条件 (供 list/count/stats 复用, 遵循 DRY)

        Args:
            tenant_id: 租户 ID (必填)
            user_id: 用户 ID (可选)
            memory_type: 记忆类型过滤 (可选)
            status: 状态过滤 "valid"(有效) | "invalid"(失效) | None(全部)
            min_confidence: 最低置信度
            q: 内容模糊匹配关键词 (可选)

        Returns:
            list: SQLAlchemy 过滤条件列表
        """
        conditions = [StructuredMemory.tenant_id == tenant_id]
        if user_id:
            conditions.append(StructuredMemory.user_id == user_id)
        if agent_id:
            conditions.append(StructuredMemory.agent_id == agent_id)
        if memory_type:
            conditions.append(StructuredMemory.memory_type == memory_type)
        if status == "valid":
            conditions.append(StructuredMemory.valid_to.is_(None))
        elif status == "invalid":
            conditions.append(StructuredMemory.valid_to.isnot(None))
        if min_confidence > 0:
            conditions.append(StructuredMemory.confidence >= min_confidence)
        if q:
            conditions.append(StructuredMemory.content.ilike(f"%{q}%"))
        return conditions

    async def list_memories_async(
        self,
        tenant_id: str,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        status: Optional[str] = None,
        min_confidence: float = 0.0,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        order_by: str = "created_at",
        agent_id: Optional[str] = None,
    ) -> tuple[List[StructuredMemory], int]:
        """异步列出记忆 (含失效记忆), 返回 (当前页记忆列表, 总数)

        与 get_valid_memories 的区别: 本方法默认不过滤失效记忆,
        供治理面板展示"生效中 + 已失效"全量记忆。

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID (可选)
            memory_type: 记忆类型过滤 (可选)
            status: "valid" | "invalid" | None(全部)
            min_confidence: 最低置信度
            q: 内容模糊搜索
            limit: 每页数量
            offset: 偏移量
            order_by: 排序字段 "created_at" | "confidence" | "valid_from"

        Returns:
            tuple[List[StructuredMemory], int]: (记忆列表, 匹配总数)
        """
        session = self.session  # type: ignore
        conditions = self._memory_filter_conditions(
            tenant_id, user_id, memory_type, status, min_confidence, q, agent_id
        )

        # 总数 (分页前)
        count_stmt = (
            select(func.count()).select_from(StructuredMemory).where(and_(*conditions))
        )
        total = (await session.execute(count_stmt)).scalar_one()

        # 排序字段白名单 (防止任意列注入)
        order_col = {
            "confidence": StructuredMemory.confidence,
            "valid_from": StructuredMemory.valid_from,
        }.get(order_by, StructuredMemory.created_at)

        stmt = (
            select(StructuredMemory)
            .where(and_(*conditions))
            .order_by(order_col.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all()), total

    async def count_memories_async(
        self,
        tenant_id: str,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> int:
        """异步统计匹配条件的记忆数量"""
        session = self.session  # type: ignore
        conditions = self._memory_filter_conditions(
            tenant_id, user_id, memory_type, status
        )
        stmt = select(func.count()).select_from(StructuredMemory).where(and_(*conditions))
        return (await session.execute(stmt)).scalar_one()

    async def stats_async(
        self, tenant_id: str, user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """异步聚合记忆统计 (供运维面板与"系统测试"章节)

        Returns:
            dict: total / valid / invalid / superseded / by_type /
                  avg_confidence / conflict_rate
        """
        session = self.session  # type: ignore
        base = self._memory_filter_conditions(tenant_id, user_id)

        async def _count(extra: Optional[list] = None) -> int:
            conds = base + (extra or [])
            stmt = select(func.count()).select_from(StructuredMemory).where(and_(*conds))
            return (await session.execute(stmt)).scalar_one()

        total = await _count()
        valid = await _count([StructuredMemory.valid_to.is_(None)])
        invalid = total - valid
        superseded = await _count([StructuredMemory.superseded_by_id.isnot(None)])

        # 按类型分组
        type_stmt = (
            select(StructuredMemory.memory_type, func.count())
            .where(and_(*base))
            .group_by(StructuredMemory.memory_type)
        )
        by_type = {row[0]: row[1] for row in (await session.execute(type_stmt)).all()}

        # 平均置信度
        avg_conf = (
            await session.execute(
                select(func.avg(StructuredMemory.confidence)).where(and_(*base))
            )
        ).scalar_one()

        return {
            "total": total,
            "valid": valid,
            "invalid": invalid,
            "superseded": superseded,
            "by_type": by_type,
            "avg_confidence": round(float(avg_conf), 4) if avg_conf is not None else 0.0,
            "conflict_rate": round(invalid / total, 4) if total else 0.0,
        }
