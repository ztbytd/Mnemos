"""语义召回器 - 基于向量相似度检索

使用 L2 向量层 (pgvector) 进行语义相似度检索
"""

import logging
from typing import List, Tuple

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import StructuredMemory
from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.utils.embedding import get_embedding_service

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """语义召回器

    设计原则:
    - 基于 L2 向量层进行相似度检索
    - 使用 pgvector 的余弦相似度
    - 自动过滤已失效的记忆
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化语义召回器

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)
        self.vector_repo = VectorMemoryRepository(session)
        self.embedding_service = get_embedding_service()

    def retrieve(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
        min_similarity: float = 0.0,
        agent_id: str = "default",
        include_inactive: bool = False,
    ) -> List[Tuple[StructuredMemory, float]]:
        """语义召回 (同步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            min_similarity: 最低相似度阈值 [0, 1]

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 相似度分数) 列表
        """
        # 生成查询向量
        logger.debug(f"Generating query embedding for: {query[:50]}...")
        query_embedding = self.embedding_service.generate_embedding(query)

        # 执行相似度检索
        logger.debug(
            f"Searching similar memories for tenant={tenant_id}, user={user_id}, "
            f"limit={limit}, min_similarity={min_similarity}"
        )
        results = self.vector_repo.search_similar(
            tenant_id=tenant_id,
            user_id=user_id,
            query_embedding=query_embedding,
            limit=limit,
            min_similarity=min_similarity,
            agent_id=agent_id,
            include_inactive=include_inactive,
        )

        # 提取结构化记忆和相似度分数
        memories_with_scores = [
            (structured_memory, similarity)
            for vector_memory, structured_memory, similarity in results
        ]

        logger.info(
            f"Semantic retrieval found {len(memories_with_scores)} memories "
            f"for query: {query[:50]}..."
        )

        return memories_with_scores

    async def retrieve_async(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
        min_similarity: float = 0.0,
        agent_id: str = "default",
        include_inactive: bool = False,
        query_embedding: list[float] | None = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """语义召回 (异步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            min_similarity: 最低相似度阈值 [0, 1]

        Returns:
            List[Tuple[StructuredMemory, float]]: (记忆, 相似度分数) 列表
        """
        # 生成查询向量
        if query_embedding is None:
            logger.debug(f"Generating query embedding for: {query[:50]}...")
            query_embedding = await self.embedding_service.generate_embedding_async(query)

        # 执行相似度检索
        logger.debug(
            f"Searching similar memories for tenant={tenant_id}, user={user_id}, "
            f"limit={limit}, min_similarity={min_similarity}"
        )
        results = await self.vector_repo.search_similar_async(
            tenant_id=tenant_id,
            user_id=user_id,
            query_embedding=query_embedding,
            limit=limit,
            min_similarity=min_similarity,
            agent_id=agent_id,
            include_inactive=include_inactive,
        )

        # 提取结构化记忆和相似度分数
        memories_with_scores = [
            (structured_memory, similarity)
            for vector_memory, structured_memory, similarity in results
        ]

        logger.info(
            f"Semantic retrieval found {len(memories_with_scores)} memories "
            f"for query: {query[:50]}..."
        )

        return memories_with_scores
