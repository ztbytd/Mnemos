"""ExtractionQueueRepository - 异步抽取队列管理

提供抽取队列的 CRUD 操作:
- 任务入队/出队
- 任务状态管理
- 重试机制支持
"""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from sqlalchemy import select, and_, or_, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import ExtractionQueue


class ExtractionQueueRepository:
    """异步抽取队列 Repository

    设计原则:
    - 支持优先级调度
    - 支持重试机制
    - 保证同一用户的任务顺序执行
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    async def enqueue_async(
        self,
        event_id: UUID,
        tenant_id: str,
        user_id: str,
        priority: int = 0,
    ) -> ExtractionQueue:
        """异步将任务加入队列

        Args:
            event_id: 事件 ID
            tenant_id: 租户 ID
            user_id: 用户 ID
            priority: 优先级 (数字越大优先级越高)

        Returns:
            ExtractionQueue: 创建的队列任务
        """
        task = ExtractionQueue(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            priority=priority,
            status="pending",
        )

        session = self.session  # type: ignore
        session.add(task)
        await session.flush()
        await session.refresh(task)
        return task

    def enqueue(
        self,
        event_id: UUID,
        tenant_id: str,
        user_id: str,
        priority: int = 0,
    ) -> ExtractionQueue:
        """同步将任务加入队列

        Args:
            event_id: 事件 ID
            tenant_id: 租户 ID
            user_id: 用户 ID
            priority: 优先级 (数字越大优先级越高)

        Returns:
            ExtractionQueue: 创建的队列任务
        """
        task = ExtractionQueue(
            event_id=event_id,
            tenant_id=tenant_id,
            user_id=user_id,
            priority=priority,
            status="pending",
        )

        session = self.session  # type: ignore
        session.add(task)
        session.flush()
        session.refresh(task)
        return task

    async def get_by_id_async(self, id: int) -> Optional[ExtractionQueue]:
        """异步根据主键 ID 查询任务

        Args:
            id: 主键 ID

        Returns:
            Optional[ExtractionQueue]: 任务对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.id == id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_id(self, id: int) -> Optional[ExtractionQueue]:
        """同步根据主键 ID 查询任务

        Args:
            id: 主键 ID

        Returns:
            Optional[ExtractionQueue]: 任务对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.id == id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_event_id_async(self, event_id: UUID) -> Optional[ExtractionQueue]:
        """异步根据事件 ID 查询任务

        Args:
            event_id: 事件 ID

        Returns:
            Optional[ExtractionQueue]: 任务对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = (
            select(ExtractionQueue)
            .where(ExtractionQueue.event_id == event_id)
            .order_by(ExtractionQueue.id.asc())
            .limit(1)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_event_id(self, event_id: UUID) -> Optional[ExtractionQueue]:
        """同步根据事件 ID 查询任务

        Args:
            event_id: 事件 ID

        Returns:
            Optional[ExtractionQueue]: 任务对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = (
            select(ExtractionQueue)
            .where(ExtractionQueue.event_id == event_id)
            .order_by(ExtractionQueue.id.asc())
            .limit(1)
        )
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_async(self, task: ExtractionQueue) -> None:
        """Flush changes made to an existing queue task."""
        session = self.session  # type: ignore
        session.add(task)
        await session.flush()

    def update(self, task: ExtractionQueue) -> None:
        """Flush changes made to an existing queue task."""
        session = self.session  # type: ignore
        session.add(task)
        session.flush()

    async def get_next_pending_async(
        self,
        user_id: Optional[str] = None,
    ) -> Optional[ExtractionQueue]:
        """异步获取下一个待处理任务

        按优先级和创建时间排序

        Args:
            user_id: 用户 ID 过滤 (可选,用于保证顺序执行)

        Returns:
            Optional[ExtractionQueue]: 待处理任务,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "pending")

        if user_id:
            stmt = stmt.where(ExtractionQueue.user_id == user_id)

        stmt = stmt.order_by(
            ExtractionQueue.priority.desc(),
            ExtractionQueue.created_at.asc(),
        ).limit(1)

        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_next_pending(
        self,
        user_id: Optional[str] = None,
    ) -> Optional[ExtractionQueue]:
        """同步获取下一个待处理任务

        按优先级和创建时间排序

        Args:
            user_id: 用户 ID 过滤 (可选,用于保证顺序执行)

        Returns:
            Optional[ExtractionQueue]: 待处理任务,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "pending")

        if user_id:
            stmt = stmt.where(ExtractionQueue.user_id == user_id)

        stmt = stmt.order_by(
            ExtractionQueue.priority.desc(),
            ExtractionQueue.created_at.asc(),
        ).limit(1)

        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def mark_processing_async(self, task_id: int) -> None:
        """异步标记任务为处理中

        Args:
            task_id: 任务主键 ID
        """
        task = await self.get_by_id_async(task_id)
        if task:
            task.status = "processing"
            task.started_at = datetime.utcnow()
            session = self.session  # type: ignore
            await session.flush()

    def mark_processing(self, task_id: int) -> None:
        """同步标记任务为处理中

        Args:
            task_id: 任务主键 ID
        """
        task = self.get_by_id(task_id)
        if task:
            task.status = "processing"
            task.started_at = datetime.utcnow()
            session = self.session  # type: ignore
            session.flush()

    async def mark_completed_async(self, task_id: int) -> None:
        """异步标记任务为已完成

        Args:
            task_id: 任务主键 ID
        """
        task = await self.get_by_id_async(task_id)
        if task:
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            session = self.session  # type: ignore
            await session.flush()

    def mark_completed(self, task_id: int) -> None:
        """同步标记任务为已完成

        Args:
            task_id: 任务主键 ID
        """
        task = self.get_by_id(task_id)
        if task:
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            session = self.session  # type: ignore
            session.flush()

    async def mark_failed_async(
        self,
        task_id: int,
        error_message: str,
        can_retry: bool = True,
    ) -> None:
        """异步标记任务为失败

        Args:
            task_id: 任务主键 ID
            error_message: 错误信息
            can_retry: 是否可以重试
        """
        task = await self.get_by_id_async(task_id)
        if task:
            task.retry_count += 1
            task.error_message = error_message

            if can_retry and task.can_retry():
                # 可以重试,重置为 pending
                task.status = "pending"
                task.started_at = None
            else:
                # 不可重试或超过最大重试次数
                task.status = "failed"
                task.completed_at = datetime.utcnow()

            session = self.session  # type: ignore
            await session.flush()

    def mark_failed(
        self,
        task_id: int,
        error_message: str,
        can_retry: bool = True,
    ) -> None:
        """同步标记任务为失败

        Args:
            task_id: 任务主键 ID
            error_message: 错误信息
            can_retry: 是否可以重试
        """
        task = self.get_by_id(task_id)
        if task:
            task.retry_count += 1
            task.error_message = error_message

            if can_retry and task.can_retry():
                # 可以重试,重置为 pending
                task.status = "pending"
                task.started_at = None
            else:
                # 不可重试或超过最大重试次数
                task.status = "failed"
                task.completed_at = datetime.utcnow()

            session = self.session  # type: ignore
            session.flush()

    async def get_pending_count_async(self, user_id: Optional[str] = None) -> int:
        """异步获取待处理任务数量

        Args:
            user_id: 用户 ID 过滤 (可选)

        Returns:
            int: 待处理任务数量
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "pending")

        if user_id:
            stmt = stmt.where(ExtractionQueue.user_id == user_id)

        result = await session.execute(stmt)
        return len(list(result.scalars().all()))

    def get_pending_count(self, user_id: Optional[str] = None) -> int:
        """同步获取待处理任务数量

        Args:
            user_id: 用户 ID 过滤 (可选)

        Returns:
            int: 待处理任务数量
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "pending")

        if user_id:
            stmt = stmt.where(ExtractionQueue.user_id == user_id)

        result = session.execute(stmt)
        return len(list(result.scalars().all()))

    async def get_failed_tasks_async(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> List[ExtractionQueue]:
        """异步获取失败任务列表

        Args:
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[ExtractionQueue]: 失败任务列表
        """
        session = self.session  # type: ignore
        stmt = (
            select(ExtractionQueue)
            .where(ExtractionQueue.status == "failed")
            .order_by(ExtractionQueue.completed_at.desc())
            .limit(limit)
            .offset(offset)
        )

        result = await session.execute(stmt)
        return list(result.scalars().all())

    def get_failed_tasks(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> List[ExtractionQueue]:
        """同步获取失败任务列表

        Args:
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            List[ExtractionQueue]: 失败任务列表
        """
        session = self.session  # type: ignore
        stmt = (
            select(ExtractionQueue)
            .where(ExtractionQueue.status == "failed")
            .order_by(ExtractionQueue.completed_at.desc())
            .limit(limit)
            .offset(offset)
        )

        result = session.execute(stmt)
        return list(result.scalars().all())

    async def delete_completed_tasks_async(
        self,
        before_time: Optional[datetime] = None,
    ) -> int:
        """异步删除已完成的任务 (清理操作)

        Args:
            before_time: 删除此时间之前完成的任务 (可选)

        Returns:
            int: 删除的任务数量
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "completed")

        if before_time:
            stmt = stmt.where(ExtractionQueue.completed_at <= before_time)

        result = await session.execute(stmt)
        tasks = list(result.scalars().all())

        for task in tasks:
            await session.delete(task)

        await session.flush()
        return len(tasks)

    def delete_completed_tasks(
        self,
        before_time: Optional[datetime] = None,
    ) -> int:
        """同步删除已完成的任务 (清理操作)

        Args:
            before_time: 删除此时间之前完成的任务 (可选)

        Returns:
            int: 删除的任务数量
        """
        session = self.session  # type: ignore
        stmt = select(ExtractionQueue).where(ExtractionQueue.status == "completed")

        if before_time:
            stmt = stmt.where(ExtractionQueue.completed_at <= before_time)

        result = session.execute(stmt)
        tasks = list(result.scalars().all())

        for task in tasks:
            session.delete(task)

        session.flush()
        return len(tasks)
