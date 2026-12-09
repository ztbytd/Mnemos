"""VectorMemoryRepository 单元测试

注意: 由于 SQLite 不支持 pgvector 扩展,向量相似度检索测试需要在集成测试中使用真实 PostgreSQL 数据库进行测试。
这里主要测试基础的 CRUD 操作。
"""

from uuid import uuid4
from types import SimpleNamespace

import pytest

from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository


class TestVectorMemoryRepository:
    """VectorMemoryRepository 测试类"""

    def test_create_vector_memory(self, db_session, sample_memory_data, sample_vector_data):
        """测试创建向量记忆"""
        # 先创建结构化记忆
        mem_repo = StructuredMemoryRepository(db_session)
        memory = mem_repo.create(**sample_memory_data)

        # 创建向量记忆
        vec_repo = VectorMemoryRepository(db_session)
        vector_memory = vec_repo.create(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        assert vector_memory.id is not None
        assert vector_memory.memory_id == memory.id
        assert vector_memory.tenant_id == sample_memory_data["tenant_id"]
        assert vector_memory.user_id == sample_memory_data["user_id"]

    def test_get_by_memory_id(self, db_session, sample_memory_data, sample_vector_data):
        """测试根据 memory_id 查询向量记忆"""
        # 创建结构化记忆
        mem_repo = StructuredMemoryRepository(db_session)
        memory = mem_repo.create(**sample_memory_data)

        # 创建向量记忆
        vec_repo = VectorMemoryRepository(db_session)
        created = vec_repo.create(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        # 查询
        fetched = vec_repo.get_by_memory_id(memory.id)

        assert fetched is not None
        assert fetched.id == created.id

    def test_get_by_memory_ids(self, db_session, sample_memory_data, sample_vector_data):
        """测试一次查询多条记忆对应的向量。"""
        mem_repo = StructuredMemoryRepository(db_session)
        vec_repo = VectorMemoryRepository(db_session)
        memory_ids = []
        for _ in range(2):
            data = sample_memory_data.copy()
            data["memory_id"] = uuid4()
            memory = mem_repo.create(**data)
            memory_ids.append(memory.id)
            vec_repo.create(
                memory_id=memory.id,
                tenant_id=data["tenant_id"],
                user_id=data["user_id"],
                embedding=sample_vector_data,
            )

        fetched = vec_repo.get_by_memory_ids(memory_ids)

        assert set(fetched) == set(memory_ids)

    def test_delete_by_memory_id(self, db_session, sample_memory_data, sample_vector_data):
        """测试删除向量记忆"""
        # 创建结构化记忆
        mem_repo = StructuredMemoryRepository(db_session)
        memory = mem_repo.create(**sample_memory_data)

        # 创建向量记忆
        vec_repo = VectorMemoryRepository(db_session)
        vec_repo.create(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        # 删除
        vec_repo.delete_by_memory_id(memory.id)
        db_session.commit()

        # 验证
        fetched = vec_repo.get_by_memory_id(memory.id)
        assert fetched is None

    def test_count_by_user(self, db_session, sample_memory_data, sample_vector_data):
        """测试统计用户的向量记忆数量"""
        mem_repo = StructuredMemoryRepository(db_session)
        vec_repo = VectorMemoryRepository(db_session)

        # 创建多个向量记忆
        for i in range(3):
            data = sample_memory_data.copy()
            data["memory_id"] = uuid4()
            memory = mem_repo.create(**data)

            vec_repo.create(
                memory_id=memory.id,
                tenant_id=sample_memory_data["tenant_id"],
                user_id=sample_memory_data["user_id"],
                embedding=sample_vector_data,
            )

        # 统计
        count = vec_repo.count_by_user(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
        )

        assert count == 3

    def test_batch_create(self, db_session, sample_memory_data, sample_vector_data):
        """测试批量创建向量记忆"""
        mem_repo = StructuredMemoryRepository(db_session)
        vec_repo = VectorMemoryRepository(db_session)

        # 创建多个结构化记忆
        memory_ids = []
        for i in range(3):
            data = sample_memory_data.copy()
            data["memory_id"] = uuid4()
            memory = mem_repo.create(**data)
            memory_ids.append(memory.id)

        # 批量创建向量记忆
        vector_data = [
            (
                memory_id,
                sample_memory_data["tenant_id"],
                sample_memory_data["user_id"],
                sample_vector_data,
            )
            for memory_id in memory_ids
        ]

        vector_memories = vec_repo.batch_create(vector_data)

        assert len(vector_memories) == 3

    def test_cascade_delete(self, db_session, sample_memory_data, sample_vector_data):
        """测试级联删除 (删除结构化记忆时自动删除向量记忆)"""
        mem_repo = StructuredMemoryRepository(db_session)
        vec_repo = VectorMemoryRepository(db_session)

        # 创建记忆和向量
        memory = mem_repo.create(**sample_memory_data)
        vec_repo.create(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        # 删除结构化记忆
        db_session.delete(memory)
        db_session.commit()

        # 验证向量记忆也被删除
        vector_memory = vec_repo.get_by_memory_id(memory.id)
        assert vector_memory is None

    def test_exact_rerank_uses_full_precision_vectors(self):
        """HNSW 候选必须按完整向量重新计算最终顺序。"""
        query = [1.0, 0.0] + [0.0] * 3070
        best = SimpleNamespace(embedding=[1.0, 0.0] + [0.0] * 3070)
        second = SimpleNamespace(embedding=[0.8, 0.6] + [0.0] * 3070)
        memory_best = SimpleNamespace(id=1)
        memory_second = SimpleNamespace(id=2)

        result = VectorMemoryRepository._rerank_exact(
            [(second, memory_second), (best, memory_best)],
            query_embedding=query,
            limit=2,
            min_similarity=0.0,
        )

        assert [item[1].id for item in result] == [1, 2]
        assert result[0][2] == pytest.approx(1.0)
        assert result[1][2] == pytest.approx(0.8)

    def test_exact_cosine_rejects_mismatched_dimensions(self):
        with pytest.raises(ValueError, match="向量维度不一致"):
            VectorMemoryRepository._exact_cosine_similarity([1.0], [1.0, 0.0])


class TestVectorMemoryRepositoryAsync:
    """VectorMemoryRepository 异步测试类"""

    @pytest.mark.asyncio
    async def test_create_async(self, async_db_session, sample_memory_data, sample_vector_data):
        """测试异步创建向量记忆"""
        # 创建结构化记忆
        mem_repo = StructuredMemoryRepository(async_db_session)
        memory = await mem_repo.create_async(**sample_memory_data)

        # 创建向量记忆
        vec_repo = VectorMemoryRepository(async_db_session)
        vector_memory = await vec_repo.create_async(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        assert vector_memory.id is not None

    @pytest.mark.asyncio
    async def test_get_by_memory_id_async(self, async_db_session, sample_memory_data, sample_vector_data):
        """测试异步查询向量记忆"""
        mem_repo = StructuredMemoryRepository(async_db_session)
        vec_repo = VectorMemoryRepository(async_db_session)

        memory = await mem_repo.create_async(**sample_memory_data)
        created = await vec_repo.create_async(
            memory_id=memory.id,
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            embedding=sample_vector_data,
        )

        fetched = await vec_repo.get_by_memory_id_async(memory.id)

        assert fetched is not None
        assert fetched.id == created.id

    @pytest.mark.asyncio
    async def test_get_by_memory_ids_async(
        self, async_db_session, sample_memory_data, sample_vector_data
    ):
        """测试异步一次查询多条记忆对应的向量。"""
        mem_repo = StructuredMemoryRepository(async_db_session)
        vec_repo = VectorMemoryRepository(async_db_session)
        memory_ids = []
        for _ in range(2):
            data = sample_memory_data.copy()
            data["memory_id"] = uuid4()
            memory = await mem_repo.create_async(**data)
            memory_ids.append(memory.id)
            await vec_repo.create_async(
                memory_id=memory.id,
                tenant_id=data["tenant_id"],
                user_id=data["user_id"],
                embedding=sample_vector_data,
            )

        fetched = await vec_repo.get_by_memory_ids_async(memory_ids)

        assert set(fetched) == set(memory_ids)


# 向量相似度检索测试需要在集成测试中使用真实 PostgreSQL + pgvector 进行测试
# 参见: tests/integration/storage/test_vector_search.py
