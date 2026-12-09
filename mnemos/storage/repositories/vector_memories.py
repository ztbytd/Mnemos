"""VectorMemoryRepository - L2 向量记忆存储层

提供向量记忆的 CRUD 操作:
- 向量相似度检索
- 与 L1 结构化记忆关联
- 向量索引管理
"""

import math
from typing import List, Optional, Sequence, Tuple

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import and_, cast, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import (
    EMBEDDING_DIMENSIONS,
    StructuredMemory,
    VectorMemory,
)


class VectorMemoryRepository:
    """L2 向量记忆存储 Repository

    设计原则:
    - 支持向量相似度检索 (pgvector)
    - 与 L1 结构化记忆关联
    - 仅存储高召回价值的记忆
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    @staticmethod
    def _exact_cosine_similarity(
        stored_embedding: Sequence[float], query_embedding: Sequence[float]
    ) -> float:
        """使用数据库中保存的全精度向量计算最终相似度。"""
        if len(stored_embedding) != len(query_embedding):
            raise ValueError(
                "向量维度不一致: "
                f"stored={len(stored_embedding)}, query={len(query_embedding)}"
            )

        dot_product = sum(
            float(left) * float(right)
            for left, right in zip(stored_embedding, query_embedding, strict=True)
        )
        stored_norm = math.sqrt(
            sum(float(value) * float(value) for value in stored_embedding)
        )
        query_norm = math.sqrt(
            sum(float(value) * float(value) for value in query_embedding)
        )
        if stored_norm == 0.0 or query_norm == 0.0:
            return 0.0
        return dot_product / (stored_norm * query_norm)

    @classmethod
    def _rerank_exact(
        cls,
        rows: Sequence[Tuple[VectorMemory, StructuredMemory]],
        query_embedding: List[float],
        limit: int,
        min_similarity: float,
    ) -> List[Tuple[VectorMemory, StructuredMemory, float]]:
        """对 halfvec HNSW 候选使用完整 3072 维向量精确重排。"""
        reranked = []
        for vector_memory, structured_memory in rows:
            similarity = cls._exact_cosine_similarity(
                vector_memory.embedding, query_embedding
            )
            if similarity >= min_similarity:
                reranked.append((vector_memory, structured_memory, similarity))

        reranked.sort(key=lambda item: item[2], reverse=True)
        return reranked[:limit]

    async def create_async(
        self,
        memory_id: int,
        tenant_id: str,
        user_id: str,
        embedding: List[float],
    ) -> VectorMemory:
        """异步创建向量记忆

        Args:
            memory_id: 关联的 L1 记忆主键 ID
            tenant_id: 租户 ID
            user_id: 用户 ID
            embedding: 向量表示 (维度需匹配模型)

        Returns:
            VectorMemory: 创建的向量记忆对象
        """
        vector_memory = VectorMemory(
            memory_id=memory_id,
            tenant_id=tenant_id,
            user_id=user_id,
            embedding=embedding,
        )

        session = self.session  # type: ignore
        session.add(vector_memory)
        await session.flush()
        await session.refresh(vector_memory)
        return vector_memory

    def create(
        self,
        memory_id: int,
        tenant_id: str,
        user_id: str,
        embedding: List[float],
    ) -> VectorMemory:
        """同步创建向量记忆

        Args:
            memory_id: 关联的 L1 记忆主键 ID
            tenant_id: 租户 ID
            user_id: 用户 ID
            embedding: 向量表示 (维度需匹配模型)

        Returns:
            VectorMemory: 创建的向量记忆对象
        """
        vector_memory = VectorMemory(
            memory_id=memory_id,
            tenant_id=tenant_id,
            user_id=user_id,
            embedding=embedding,
        )

        session = self.session  # type: ignore
        session.add(vector_memory)
        session.flush()
        session.refresh(vector_memory)
        return vector_memory

    async def get_by_id_async(self, id: int) -> Optional[VectorMemory]:
        """异步根据主键 ID 查询向量记忆

        Args:
            id: 主键 ID

        Returns:
            Optional[VectorMemory]: 向量记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.id == id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_id(self, id: int) -> Optional[VectorMemory]:
        """同步根据主键 ID 查询向量记忆

        Args:
            id: 主键 ID

        Returns:
            Optional[VectorMemory]: 向量记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.id == id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_memory_id_async(self, memory_id: int) -> Optional[VectorMemory]:
        """异步根据关联的 L1 记忆 ID 查询向量记忆

        Args:
            memory_id: L1 记忆主键 ID

        Returns:
            Optional[VectorMemory]: 向量记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.memory_id == memory_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    def get_by_memory_id(self, memory_id: int) -> Optional[VectorMemory]:
        """同步根据关联的 L1 记忆 ID 查询向量记忆

        Args:
            memory_id: L1 记忆主键 ID

        Returns:
            Optional[VectorMemory]: 向量记忆对象,不存在返回 None
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.memory_id == memory_id)
        result = session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_memory_ids_async(
        self, memory_ids: Sequence[int]
    ) -> dict[int, VectorMemory]:
        """异步批量查询一组 L1 记忆对应的 L2 向量。"""
        if not memory_ids:
            return {}
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.memory_id.in_(memory_ids))
        result = await session.execute(stmt)
        return {item.memory_id: item for item in result.scalars().all()}

    def get_by_memory_ids(
        self, memory_ids: Sequence[int]
    ) -> dict[int, VectorMemory]:
        """同步批量查询一组 L1 记忆对应的 L2 向量。"""
        if not memory_ids:
            return {}
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(VectorMemory.memory_id.in_(memory_ids))
        result = session.execute(stmt)
        return {item.memory_id: item for item in result.scalars().all()}

    async def search_similar_async(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        limit: int = 20,
        min_similarity: float = 0.0,
        agent_id: str = "default",
        include_inactive: bool = False,
    ) -> List[Tuple[VectorMemory, StructuredMemory, float]]:
        """异步语义相似度检索

        使用 pgvector 的余弦相似度进行检索

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            query_embedding: 查询向量
            limit: 返回数量限制
            min_similarity: 最低相似度阈值 [0, 1]

        Returns:
            List[Tuple[VectorMemory, StructuredMemory, float]]:
                (向量记忆, 结构化记忆, 相似度分数) 的列表
        """
        session = self.session  # type: ignore

        if len(query_embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"查询向量应为 {EMBEDDING_DIMENSIONS} 维，实际为 {len(query_embedding)} 维"
            )

        # halfvec HNSW 仅用于高召回候选生成；最终分数使用原始 vector 精确计算。
        approximate_embedding = cast(
            VectorMemory.embedding, HALFVEC(EMBEDDING_DIMENSIONS)
        )
        approximate_distance = approximate_embedding.cosine_distance(query_embedding)
        candidate_limit = max(limit * 5, 100)

        conditions = [
            VectorMemory.tenant_id == tenant_id,
            VectorMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))
        stmt = (
            select(VectorMemory, StructuredMemory)
            .join(StructuredMemory, VectorMemory.memory_id == StructuredMemory.id)
            .where(and_(*conditions))
            .order_by(approximate_distance.asc())
            .limit(candidate_limit)
        )

        # HNSW 的 ANN 扫描先于租户过滤执行, 默认 ef_search 可能让本用户的
        # 候选被其他租户的行挤出；提高 ef_search 并启用严格迭代扫描, 直到
        # 收集到足够满足过滤条件的行。
        await session.execute(text("SET LOCAL hnsw.ef_search = 200"))
        await session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        result = await session.execute(stmt)
        rows = result.all()
        return self._rerank_exact(rows, query_embedding, limit, min_similarity)

    def search_similar(
        self,
        tenant_id: str,
        user_id: str,
        query_embedding: List[float],
        limit: int = 20,
        min_similarity: float = 0.0,
        agent_id: str = "default",
        include_inactive: bool = False,
    ) -> List[Tuple[VectorMemory, StructuredMemory, float]]:
        """同步语义相似度检索

        使用 pgvector 的余弦相似度进行检索

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            query_embedding: 查询向量
            limit: 返回数量限制
            min_similarity: 最低相似度阈值 [0, 1]

        Returns:
            List[Tuple[VectorMemory, StructuredMemory, float]]:
                (向量记忆, 结构化记忆, 相似度分数) 的列表
        """
        session = self.session  # type: ignore

        if len(query_embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"查询向量应为 {EMBEDDING_DIMENSIONS} 维，实际为 {len(query_embedding)} 维"
            )

        approximate_embedding = cast(
            VectorMemory.embedding, HALFVEC(EMBEDDING_DIMENSIONS)
        )
        approximate_distance = approximate_embedding.cosine_distance(query_embedding)
        candidate_limit = max(limit * 5, 100)

        conditions = [
            VectorMemory.tenant_id == tenant_id,
            VectorMemory.user_id == user_id,
            StructuredMemory.agent_id == agent_id,
        ]
        if not include_inactive:
            conditions.append(StructuredMemory.valid_to.is_(None))
        stmt = (
            select(VectorMemory, StructuredMemory)
            .join(StructuredMemory, VectorMemory.memory_id == StructuredMemory.id)
            .where(and_(*conditions))
            .order_by(approximate_distance.asc())
            .limit(candidate_limit)
        )

        # 同 search_similar_async: ANN 扫描发生在租户过滤之前。
        session.execute(text("SET LOCAL hnsw.ef_search = 200"))
        session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        result = session.execute(stmt)
        rows = result.all()
        return self._rerank_exact(rows, query_embedding, limit, min_similarity)

    async def delete_by_memory_id_async(self, memory_id: int) -> None:
        """异步删除向量记忆

        Args:
            memory_id: L1 记忆主键 ID
        """
        vector_memory = await self.get_by_memory_id_async(memory_id)
        if vector_memory:
            session = self.session  # type: ignore
            await session.delete(vector_memory)
            await session.flush()

    def delete_by_memory_id(self, memory_id: int) -> None:
        """同步删除向量记忆

        Args:
            memory_id: L1 记忆主键 ID
        """
        vector_memory = self.get_by_memory_id(memory_id)
        if vector_memory:
            session = self.session  # type: ignore
            session.delete(vector_memory)
            session.flush()

    async def count_by_user_async(self, tenant_id: str, user_id: str) -> int:
        """异步统计用户的向量记忆数量

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID

        Returns:
            int: 向量记忆数量
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(
            and_(
                VectorMemory.tenant_id == tenant_id,
                VectorMemory.user_id == user_id,
            )
        )
        result = await session.execute(stmt)
        return len(list(result.scalars().all()))

    def count_by_user(self, tenant_id: str, user_id: str) -> int:
        """同步统计用户的向量记忆数量

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID

        Returns:
            int: 向量记忆数量
        """
        session = self.session  # type: ignore
        stmt = select(VectorMemory).where(
            and_(
                VectorMemory.tenant_id == tenant_id,
                VectorMemory.user_id == user_id,
            )
        )
        result = session.execute(stmt)
        return len(list(result.scalars().all()))

    async def batch_create_async(
        self,
        vector_memories: List[Tuple[int, str, str, List[float]]],
    ) -> List[VectorMemory]:
        """异步批量创建向量记忆

        Args:
            vector_memories: (memory_id, tenant_id, user_id, embedding) 列表

        Returns:
            List[VectorMemory]: 创建的向量记忆列表
        """
        session = self.session  # type: ignore
        objects = [
            VectorMemory(
                memory_id=memory_id,
                tenant_id=tenant_id,
                user_id=user_id,
                embedding=embedding,
            )
            for memory_id, tenant_id, user_id, embedding in vector_memories
        ]

        session.add_all(objects)
        await session.flush()

        return objects

    def batch_create(
        self,
        vector_memories: List[Tuple[int, str, str, List[float]]],
    ) -> List[VectorMemory]:
        """同步批量创建向量记忆

        Args:
            vector_memories: (memory_id, tenant_id, user_id, embedding) 列表

        Returns:
            List[VectorMemory]: 创建的向量记忆列表
        """
        session = self.session  # type: ignore
        objects = [
            VectorMemory(
                memory_id=memory_id,
                tenant_id=tenant_id,
                user_id=user_id,
                embedding=embedding,
            )
            for memory_id, tenant_id, user_id, embedding in vector_memories
        ]

        session.add_all(objects)
        session.flush()

        return objects
