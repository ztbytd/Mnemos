"""关键词召回器 - 基于查询线索的文本匹配

使用模型提供的检索线索和 PostgreSQL ILIKE 召回候选
"""

import logging
from typing import List, Tuple

from sqlalchemy import and_, case, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import StructuredMemory

logger = logging.getLogger(__name__)


_MAX_KEYWORDS = 32


class KeywordRetriever:
    """关键词召回器

    设计原则:
    - 基于 L1 结构化记忆层进行全文检索
    - 使用 PostgreSQL 的 ILIKE 模糊匹配
    - 自动过滤已失效的记忆
    - 支持多关键词 OR 逻辑
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化关键词召回器

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    def _extract_keywords(self, query: str, terms: List[str] | None = None) -> List[str]:
        """Use model-provided clues without lexical patterns or fixed n-grams."""
        supplied = terms if terms else [query]
        keywords = list(dict.fromkeys(
            term.strip() for term in supplied if isinstance(term, str) and term.strip()
        ))[:_MAX_KEYWORDS]

        logger.debug(f"Extracted keywords from query: {keywords}")
        return keywords

    @staticmethod
    def _literal_pattern(term: str) -> str:
        escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{escaped}%"

    def retrieve(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
        agent_id: str = "default",
        include_inactive: bool = False,
        terms: List[str] | None = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """关键词召回 (同步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 匹配分数) 列表
            注: 匹配分数为匹配到的关键词数量 / 总关键词数量
        """
        # 提取关键词
        keywords = self._extract_keywords(query, terms)
        if not keywords:
            logger.warning("No keywords extracted from query")
            return []

        # 构建查询条件 (OR 逻辑)
        keyword_conditions = [
            StructuredMemory.content.ilike(self._literal_pattern(keyword), escape="\\")
            for keyword in keywords
        ]
        # Rank all matches before LIMIT so recency cannot hide stronger clue matches.
        match_count = sum(case((condition, 1), else_=0) for condition in keyword_conditions)

        # 构建 SQL 查询
        conditions = [
            StructuredMemory.tenant_id == tenant_id,
            StructuredMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
            or_(*keyword_conditions),
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))
        stmt = (
            select(StructuredMemory)
            .where(and_(*conditions))
            .order_by(
                match_count.desc(), StructuredMemory.created_at.desc(),
                StructuredMemory.id.desc(),
            )
            .limit(limit)
        )

        # 执行查询
        session = self.session  # type: ignore
        result = session.execute(stmt)
        memories = list(result.scalars().all())

        # 计算匹配分数 (匹配到的关键词数量 / 总关键词数量)
        memories_with_scores: List[Tuple[StructuredMemory, float]] = []
        for memory in memories:
            matched_count = sum(
                1 for keyword in keywords if keyword.lower() in memory.content.lower()
            )
            score = matched_count / len(keywords)
            memories_with_scores.append((memory, score))

        # 按分数降序排序
        memories_with_scores.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            f"Keyword retrieval found {len(memories_with_scores)} memories "
            f"for keywords: {keywords}"
        )

        return memories_with_scores

    async def retrieve_async(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
        agent_id: str = "default",
        include_inactive: bool = False,
        terms: List[str] | None = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """关键词召回 (异步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 匹配分数) 列表
        """
        # 提取关键词
        keywords = self._extract_keywords(query, terms)
        if not keywords:
            logger.warning("No keywords extracted from query")
            return []

        # 构建查询条件 (OR 逻辑)
        keyword_conditions = [
            StructuredMemory.content.ilike(self._literal_pattern(keyword), escape="\\")
            for keyword in keywords
        ]
        # Keep the async path's database window identical to the sync path.
        match_count = sum(case((condition, 1), else_=0) for condition in keyword_conditions)

        # 构建 SQL 查询
        conditions = [
            StructuredMemory.tenant_id == tenant_id,
            StructuredMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
            or_(*keyword_conditions),
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))
        stmt = (
            select(StructuredMemory)
            .where(and_(*conditions))
            .order_by(
                match_count.desc(), StructuredMemory.created_at.desc(),
                StructuredMemory.id.desc(),
            )
            .limit(limit)
        )

        # 执行查询
        session = self.session  # type: ignore
        result = await session.execute(stmt)
        memories = list(result.scalars().all())

        # 计算匹配分数 (匹配到的关键词数量 / 总关键词数量)
        memories_with_scores: List[Tuple[StructuredMemory, float]] = []
        for memory in memories:
            matched_count = sum(
                1 for keyword in keywords if keyword.lower() in memory.content.lower()
            )
            score = matched_count / len(keywords)
            memories_with_scores.append((memory, score))

        # 按分数降序排序
        memories_with_scores.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            f"Keyword retrieval found {len(memories_with_scores)} memories "
            f"for keywords: {keywords}"
        )

        return memories_with_scores
