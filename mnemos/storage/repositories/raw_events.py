"""RawEventRepository - L0 原始事件存储层

提供原始事件的 CRUD 操作:
- 幂等性写入 (基于 event_id)
- 按租户/用户查询
- 按时间范围查询
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import RawEvent


class RawEventRepository:
    """L0 原始事件存储 Repository

    设计原则:
    - 支持同步和异步操作
    - 保证幂等性 (event_id 唯一)
    - 多租户隔离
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
        event_id: UUID,
        tenant_id: str,
        user_id: str,
        event_type: str,
        content: Dict[str, Any],
        agent_id: str = "default",
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RawEvent:
        """异步创建原始事件 (幂等性保证)

        Args:
            event_id: 事件唯一标识
            tenant_id: 租户 ID
            user_id: 用户 ID
            event_type: 事件类型 (message, action, system)
            content: 事件内容 (JSON)
            session_id: 会话 ID (可选)
            metadata: 元数据 (可选)

        Returns:
            RawEvent: 创建的事件对象

        Raises:
            IntegrityError: 如果 event_id 已存在
        """
        # 检查是否已存在
        existing = await self.get_by_event_id_async(event_id)
        if existing:
            if (
                existing.tenant_id != tenant_id
                or existing.user_id != user_id
                or existing.agent_id != agent_id
                or existing.event_type != event_type
                or existing.content != content
                or existing.session_id != session_id
                or existing.event_metadata != metadata
            ):
                raise ValueError("event_id 已存在，但所属租户、用户或事件内容不一致")
            return existing

        event = RawEvent(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            event_type=event_type,
            content=content,
            event_metadata=metadata,
        )

        session = self.session  # type: ignore
        session.add(event)
        await session.flush()
        await session.refresh(event)
        return event

    def create(
        self,
        event_id: UUID,
        tenant_id: str,
        user_id: str,
        event_type: str,
        content: Dict[str, Any],
        agent_id: str = "default",
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RawEvent:
        """同步创建原始事件 (幂等性保证)

        Args:
            event_id: 事件唯一标识
            tenant_id: 租户 ID
            user_id: 用户 ID
            event_type: 事件类型 (message, action, system)
            content: 事件内容 (JSON)
            session_id: 会话 ID (可选)
            metadata: 元数据 (可选)

        Returns:
            RawEvent: 创建的事件对象

        Raises:
            IntegrityError: 如果 event_id 已存在
        """
        # 检查是否已存在
        existing = self.get_by_event_id(event_id)
        if existing:
            if (
                existing.tenant_id != tenant_id
                or existing.user_id != user_id
                or existing.agent_id != agent_id
                or existing.event_type != event_type
                or existing.content != content
                or existing.session_id != session_id
                or existing.event_metadata != metadata
            ):
                raise ValueError("event_id 已存在，但所属租户、用户或事件内容不一致")
            return existing

        event = RawEvent(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            event_type=event_type,
            content=content,
            event_metadata=metadata,
        )

        session = self.session  # type: ignore
        session.add(event)
        session.flush()
        session.refresh(event)
        return event

    async def get_by_event_id_async(self, event_id: UUID) -> Optional[RawEvent]:
        """异步根据 event_id 查询事件

        Args:
            event_id: 事件唯一标识

        Returns:
            Optional[RawEvent]: 事件对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.event_id == event_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_event_id(self, event_id: UUID) -> Optional[RawEvent]:
        """同步根据 event_id 查询事件

        Args:
            event_id: 事件唯一标识

        Returns:
            Optional[RawEvent]: 事件对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.event_id == event_id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id_async(self, id: int) -> Optional[RawEvent]:
        """异步根据主键 ID 查询事件

        Args:
            id: 主键 ID

        Returns:
            Optional[RawEvent]: 事件对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.id == id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_id(self, id: int) -> Optional[RawEvent]:
        """同步根据主键 ID 查询事件

        Args:
            id: 主键 ID

        Returns:
            Optional[RawEvent]: 事件对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.id == id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_user_async(
        self,
        tenant_id: str,
        user_id: str,
        limit: int = 100,
        offset: int = 0,
        session_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[RawEvent]:
        """异步查询用户的原始事件

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            offset: 偏移量
            session_id: 会话 ID 过滤 (可选)
            start_time: 起始时间 (可选)
            end_time: 结束时间 (可选)

        Returns:
            List[RawEvent]: 事件列表
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(
            and_(
                RawEvent.tenant_id == tenant_id,
                RawEvent.user_id == user_id,
            )
        )

        if session_id:
            stmt = stmt.where(RawEvent.session_id == session_id)

        if start_time:
            stmt = stmt.where(RawEvent.created_at >= start_time)

        if end_time:
            stmt = stmt.where(RawEvent.created_at <= end_time)

        stmt = stmt.order_by(RawEvent.created_at.desc()).limit(limit).offset(offset)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_by_user(
        self,
        tenant_id: str,
        user_id: str,
        limit: int = 100,
        offset: int = 0,
        session_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> List[RawEvent]:
        """同步查询用户的原始事件

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            offset: 偏移量
            session_id: 会话 ID 过滤 (可选)
            start_time: 起始时间 (可选)
            end_time: 结束时间 (可选)

        Returns:
            List[RawEvent]: 事件列表
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(
            and_(
                RawEvent.tenant_id == tenant_id,
                RawEvent.user_id == user_id,
            )
        )

        if session_id:
            stmt = stmt.where(RawEvent.session_id == session_id)

        if start_time:
            stmt = stmt.where(RawEvent.created_at >= start_time)

        if end_time:
            stmt = stmt.where(RawEvent.created_at <= end_time)

        stmt = stmt.order_by(RawEvent.created_at.desc()).limit(limit).offset(offset)

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_event_ids_async(
        self,
        event_ids: List[UUID],
    ) -> List[RawEvent]:
        """异步批量查询事件

        Args:
            event_ids: 事件 ID 列表

        Returns:
            List[RawEvent]: 事件列表
        """
        if not event_ids:
            return []

        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.event_id.in_(event_ids))
        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_by_event_ids(
        self,
        event_ids: List[UUID],
    ) -> List[RawEvent]:
        """同步批量查询事件

        Args:
            event_ids: 事件 ID 列表

        Returns:
            List[RawEvent]: 事件列表
        """
        if not event_ids:
            return []

        session = self.session  # type: ignore
        stmt = select(RawEvent).where(RawEvent.event_id.in_(event_ids))
        result = session.execute(stmt)
        return list(result.scalars().all())

    async def count_by_user_async(
        self,
        tenant_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> int:
        """异步统计用户的事件数量

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            session_id: 会话 ID 过滤 (可选)
            start_time: 起始时间 (可选)
            end_time: 结束时间 (可选)

        Returns:
            int: 事件数量
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(
            and_(
                RawEvent.tenant_id == tenant_id,
                RawEvent.user_id == user_id,
            )
        )

        if session_id:
            stmt = stmt.where(RawEvent.session_id == session_id)

        if start_time:
            stmt = stmt.where(RawEvent.created_at >= start_time)

        if end_time:
            stmt = stmt.where(RawEvent.created_at <= end_time)

        result = await session.execute(stmt)
        return len(list(result.scalars().all()))

    def count_by_user(
        self,
        tenant_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> int:
        """同步统计用户的事件数量

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            session_id: 会话 ID 过滤 (可选)
            start_time: 起始时间 (可选)
            end_time: 结束时间 (可选)

        Returns:
            int: 事件数量
        """
        session = self.session  # type: ignore
        stmt = select(RawEvent).where(
            and_(
                RawEvent.tenant_id == tenant_id,
                RawEvent.user_id == user_id,
            )
        )

        if session_id:
            stmt = stmt.where(RawEvent.session_id == session_id)

        if start_time:
            stmt = stmt.where(RawEvent.created_at >= start_time)

        if end_time:
            stmt = stmt.where(RawEvent.created_at <= end_time)

        result = session.execute(stmt)
        return len(list(result.scalars().all()))
