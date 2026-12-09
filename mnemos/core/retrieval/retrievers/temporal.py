"""时序召回器 - 基于时间范围过滤

按时间范围检索记忆,支持最近记忆、特定时间段等场景
"""

import logging
from datetime import datetime
from typing import List, Optional, Tuple

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import StructuredMemory

logger = logging.getLogger(__name__)


class TimeRange:
    """时间范围定义"""

    def __init__(self, start: Optional[datetime] = None, end: Optional[datetime] = None):
        """初始化时间范围

        Args:
            start: 开始时间 (None 表示无限制)
            end: 结束时间 (None 表示无限制)
        """
        self.start = start
        self.end = end

    def __repr__(self) -> str:
        return f"TimeRange(start={self.start}, end={self.end})"


class TemporalRetriever:
    """时序召回器

    设计原则:
    - 基于 L1 结构化记忆层按时间范围过滤
    - 支持开放时间范围 (start/end 可为 None)
    - 自动过滤已失效的记忆
    - 按时间倒序返回 (最新的在前)
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化时序召回器

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    def retrieve(
        self,
        tenant_id: str,
        user_id: str,
        time_range: Optional[TimeRange] = None,
        limit: int = 20,
        memory_types: Optional[List[str]] = None,
        agent_id: str = "default",
        include_inactive: bool = False,
    ) -> List[Tuple[StructuredMemory, float]]:
        """时序召回 (同步)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            time_range: 时间范围 (None 表示不限制)
            limit: 返回数量限制
            memory_types: 记忆类型过滤 (None 表示不限制)

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 时间相关性分数) 列表
            注: 时间相关性分数为 1.0 (时序召回不计算相关性,统一为 1.0)
        """
        # 构建基础查询条件
        conditions = [
            StructuredMemory.tenant_id == tenant_id,
            StructuredMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))

        # 添加时间范围条件
        if time_range:
            if time_range.start:
                conditions.append(StructuredMemory.created_at >= time_range.start)
                logger.debug(f"Time filter: start >= {time_range.start}")
            if time_range.end:
                conditions.append(StructuredMemory.created_at <= time_range.end)
                logger.debug(f"Time filter: end <= {time_range.end}")

        # 添加记忆类型过滤
        if memory_types:
            conditions.append(StructuredMemory.memory_type.in_(memory_types))
            logger.debug(f"Memory type filter: {memory_types}")

        # 构建 SQL 查询
        stmt = (
            select(StructuredMemory)
            .where(and_(*conditions))
            .order_by(StructuredMemory.created_at.desc())  # 按时间倒序
            .limit(limit)
        )

        # 执行查询
        session = self.session  # type: ignore
        result = session.execute(stmt)
        memories = list(result.scalars().all())

        # 时序召回不计算相关性分数,统一返回 1.0
        memories_with_scores = [(memory, 1.0) for memory in memories]

        logger.info(
            f"Temporal retrieval found {len(memories_with_scores)} memories "
            f"for time_range={time_range}"
        )

        return memories_with_scores

    async def retrieve_async(
        self,
        tenant_id: str,
        user_id: str,
        time_range: Optional[TimeRange] = None,
        limit: int = 20,
        memory_types: Optional[List[str]] = None,
        agent_id: str = "default",
        include_inactive: bool = False,
    ) -> List[Tuple[StructuredMemory, float]]:
        """时序召回 (异步)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            time_range: 时间范围 (None 表示不限制)
            limit: 返回数量限制
            memory_types: 记忆类型过滤 (None 表示不限制)

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 时间相关性分数) 列表
        """
        # 构建基础查询条件
        conditions = [
            StructuredMemory.tenant_id == tenant_id,
            StructuredMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))

        # 添加时间范围条件
        if time_range:
            if time_range.start:
                conditions.append(StructuredMemory.created_at >= time_range.start)
                logger.debug(f"Time filter: start >= {time_range.start}")
            if time_range.end:
                conditions.append(StructuredMemory.created_at <= time_range.end)
                logger.debug(f"Time filter: end <= {time_range.end}")

        # 添加记忆类型过滤
        if memory_types:
            conditions.append(StructuredMemory.memory_type.in_(memory_types))
            logger.debug(f"Memory type filter: {memory_types}")

        # 构建 SQL 查询
        stmt = (
            select(StructuredMemory)
            .where(and_(*conditions))
            .order_by(StructuredMemory.created_at.desc())  # 按时间倒序
            .limit(limit)
        )

        # 执行查询
        session = self.session  # type: ignore
        result = await session.execute(stmt)
        memories = list(result.scalars().all())

        # 时序召回不计算相关性分数,统一返回 1.0
        memories_with_scores = [(memory, 1.0) for memory in memories]

        logger.info(
            f"Temporal retrieval found {len(memories_with_scores)} memories "
            f"for time_range={time_range}"
        )

        return memories_with_scores

    def retrieve_recent(
        self,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
    ) -> List[Tuple[StructuredMemory, float]]:
        """召回最近的记忆 (同步)

        便捷方法,相当于 retrieve(time_range=None, limit=limit)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 时间相关性分数) 列表
        """
        return self.retrieve(
            tenant_id=tenant_id,
            user_id=user_id,
            time_range=None,
            limit=limit,
        )

    async def retrieve_recent_async(
        self,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
    ) -> List[Tuple[StructuredMemory, float]]:
        """召回最近的记忆 (异步)

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 时间相关性分数) 列表
        """
        return await self.retrieve_async(
            tenant_id=tenant_id,
            user_id=user_id,
            time_range=None,
            limit=limit,
        )
