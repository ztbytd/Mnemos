"""MemoryFeedbackRepository - 记忆反馈存储层

提供记忆反馈的 CRUD 操作:
- 创建反馈
- 查询反馈列表
- 更新反馈状态
- 批量查询
"""

from datetime import datetime
from typing import List, Optional, Literal

from sqlalchemy import select, and_, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import MemoryFeedback


class MemoryFeedbackRepository:
    """记忆反馈 Repository

    设计原则:
    - 支持同步和异步操作
    - 多租户隔离 (通过 memory_id 关联)
    - 支持状态管理和复核工作流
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
        memory_id: int,
        feedback_type: Literal["incorrect", "outdated", "conflict", "correct"],
        comment: Optional[str] = None,
        reporter: Optional[str] = None,
    ) -> MemoryFeedback:
        """异步创建反馈

        Args:
            memory_id: 记忆 ID
            feedback_type: 反馈类型
            comment: 反馈内容 (可选)
            reporter: 报告者 (可选)

        Returns:
            MemoryFeedback: 创建的反馈对象
        """
        feedback = MemoryFeedback(
            memory_id=memory_id,
            feedback_type=feedback_type,
            comment=comment,
            reporter=reporter,
            status="pending",
        )

        session = self.session  # type: ignore
        session.add(feedback)
        await session.flush()
        await session.refresh(feedback)
        return feedback

    def create(
        self,
        memory_id: int,
        feedback_type: Literal["incorrect", "outdated", "conflict", "correct"],
        comment: Optional[str] = None,
        reporter: Optional[str] = None,
    ) -> MemoryFeedback:
        """同步创建反馈

        Args:
            memory_id: 记忆 ID
            feedback_type: 反馈类型
            comment: 反馈内容 (可选)
            reporter: 报告者 (可选)

        Returns:
            MemoryFeedback: 创建的反馈对象
        """
        feedback = MemoryFeedback(
            memory_id=memory_id,
            feedback_type=feedback_type,
            comment=comment,
            reporter=reporter,
            status="pending",
        )

        session = self.session  # type: ignore
        session.add(feedback)
        session.flush()
        session.refresh(feedback)
        return feedback

    async def get_by_id_async(self, feedback_id: int) -> Optional[MemoryFeedback]:
        """异步根据 ID 查询反馈

        Args:
            feedback_id: 反馈 ID

        Returns:
            Optional[MemoryFeedback]: 反馈对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback).where(MemoryFeedback.id == feedback_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_id(self, feedback_id: int) -> Optional[MemoryFeedback]:
        """同步根据 ID 查询反馈

        Args:
            feedback_id: 反馈 ID

        Returns:
            Optional[MemoryFeedback]: 反馈对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback).where(MemoryFeedback.id == feedback_id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_memory_async(
        self,
        memory_id: int,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
    ) -> List[MemoryFeedback]:
        """异步查询某条记忆的所有反馈

        Args:
            memory_id: 记忆 ID
            status: 状态过滤 (可选)

        Returns:
            List[MemoryFeedback]: 反馈列表
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback).where(MemoryFeedback.memory_id == memory_id)

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        stmt = stmt.order_by(
            MemoryFeedback.created_at.desc(), MemoryFeedback.id.desc()
        )

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_by_memory(
        self,
        memory_id: int,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
    ) -> List[MemoryFeedback]:
        """同步查询某条记忆的所有反馈

        Args:
            memory_id: 记忆 ID
            status: 状态过滤 (可选)

        Returns:
            List[MemoryFeedback]: 反馈列表
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback).where(MemoryFeedback.memory_id == memory_id)

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        stmt = stmt.order_by(
            MemoryFeedback.created_at.desc(), MemoryFeedback.id.desc()
        )

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def list_async(
        self,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
        feedback_type: Optional[Literal["incorrect", "outdated", "conflict", "correct"]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[MemoryFeedback]:
        """异步查询反馈列表

        Args:
            status: 状态过滤 (可选)
            feedback_type: 反馈类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[MemoryFeedback]: 反馈列表
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback)

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        if feedback_type:
            stmt = stmt.where(MemoryFeedback.feedback_type == feedback_type)

        stmt = stmt.order_by(
            MemoryFeedback.created_at.desc(), MemoryFeedback.id.desc()
        ).limit(limit).offset(offset)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def list(
        self,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
        feedback_type: Optional[Literal["incorrect", "outdated", "conflict", "correct"]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[MemoryFeedback]:
        """同步查询反馈列表

        Args:
            status: 状态过滤 (可选)
            feedback_type: 反馈类型过滤 (可选)
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[MemoryFeedback]: 反馈列表
        """
        session = self.session  # type: ignore
        stmt = select(MemoryFeedback)

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        if feedback_type:
            stmt = stmt.where(MemoryFeedback.feedback_type == feedback_type)

        stmt = stmt.order_by(
            MemoryFeedback.created_at.desc(), MemoryFeedback.id.desc()
        ).limit(limit).offset(offset)

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def update_status_async(
        self,
        feedback_id: int,
        status: Literal["pending", "reviewed", "resolved"],
        resolution_note: Optional[str] = None,
        resolved_by: Optional[str] = None,
    ) -> Optional[MemoryFeedback]:
        """异步更新反馈状态

        Args:
            feedback_id: 反馈 ID
            status: 新状态
            resolution_note: 处理备注 (可选)
            resolved_by: 处理者 (可选)

        Returns:
            Optional[MemoryFeedback]: 更新后的反馈对象,不存在返回 None
        """
        session = self.session  # type: ignore
        feedback = await self.get_by_id_async(feedback_id)

        if not feedback:
            return None

        feedback.status = status
        if resolution_note is not None:
            feedback.resolution_note = resolution_note
        if resolved_by is not None:
            feedback.resolved_by = resolved_by
        if status == "resolved":
            feedback.resolved_at = datetime.utcnow()
        else:
            feedback.resolved_at = None

        await session.flush()
        await session.refresh(feedback)
        return feedback

    def update_status(
        self,
        feedback_id: int,
        status: Literal["pending", "reviewed", "resolved"],
        resolution_note: Optional[str] = None,
        resolved_by: Optional[str] = None,
    ) -> Optional[MemoryFeedback]:
        """同步更新反馈状态

        Args:
            feedback_id: 反馈 ID
            status: 新状态
            resolution_note: 处理备注 (可选)
            resolved_by: 处理者 (可选)

        Returns:
            Optional[MemoryFeedback]: 更新后的反馈对象,不存在返回 None
        """
        session = self.session  # type: ignore
        feedback = self.get_by_id(feedback_id)

        if not feedback:
            return None

        feedback.status = status
        if resolution_note is not None:
            feedback.resolution_note = resolution_note
        if resolved_by is not None:
            feedback.resolved_by = resolved_by
        if status == "resolved":
            feedback.resolved_at = datetime.utcnow()
        else:
            feedback.resolved_at = None

        session.flush()
        session.refresh(feedback)
        return feedback

    async def count_by_status_async(
        self,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
    ) -> int:
        """异步统计反馈数量

        Args:
            status: 状态过滤 (可选)

        Returns:
            int: 反馈数量
        """
        session = self.session  # type: ignore
        stmt = select(func.count(MemoryFeedback.id))

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        result = await session.execute(stmt)
        return result.scalar_one()

    def count_by_status(
        self,
        status: Optional[Literal["pending", "reviewed", "resolved"]] = None,
    ) -> int:
        """同步统计反馈数量

        Args:
            status: 状态过滤 (可选)

        Returns:
            int: 反馈数量
        """
        session = self.session  # type: ignore
        stmt = select(func.count(MemoryFeedback.id))

        if status:
            stmt = stmt.where(MemoryFeedback.status == status)

        result = session.execute(stmt)
        return result.scalar_one()
