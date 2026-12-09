"""StructuredMemoryRepository 单元测试"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository


class TestStructuredMemoryRepository:
    """StructuredMemoryRepository 测试类"""

    def test_create_memory(self, db_session, sample_memory_data):
        """测试创建结构化记忆"""
        repo = StructuredMemoryRepository(db_session)

        memory = repo.create(**sample_memory_data)

        assert memory.id is not None
        assert memory.memory_id == sample_memory_data["memory_id"]
        assert memory.tenant_id == sample_memory_data["tenant_id"]
        assert memory.user_id == sample_memory_data["user_id"]
        assert memory.memory_type == sample_memory_data["memory_type"]
        assert memory.content == sample_memory_data["content"]
        assert memory.confidence == sample_memory_data["confidence"]
        assert memory.valid_to is None  # 默认有效

    def test_get_by_memory_id(self, db_session, sample_memory_data):
        """测试根据 memory_id 查询"""
        repo = StructuredMemoryRepository(db_session)

        created = repo.create(**sample_memory_data)
        fetched = repo.get_by_memory_id(sample_memory_data["memory_id"])

        assert fetched is not None
        assert fetched.id == created.id

    def test_exists_for_source_event(self, db_session, sample_memory_data):
        repo = StructuredMemoryRepository(db_session)
        source_event_id = uuid4()
        data = sample_memory_data.copy()
        data["source_event_ids"] = [source_event_id]
        repo.create(**data)

        assert repo.exists_for_source_event(source_event_id)
        assert not repo.exists_for_source_event(uuid4())

    def test_get_by_source_event_is_tenant_and_user_scoped(
        self, db_session, sample_memory_data
    ):
        repo = StructuredMemoryRepository(db_session)
        source_event_id = uuid4()
        expected_data = sample_memory_data.copy()
        expected_data["memory_id"] = uuid4()
        expected_data["source_event_ids"] = [source_event_id]
        expected = repo.create(**expected_data)

        other_user_data = sample_memory_data.copy()
        other_user_data["memory_id"] = uuid4()
        other_user_data["user_id"] = "other-user"
        other_user_data["source_event_ids"] = [source_event_id]
        repo.create(**other_user_data)

        memories = repo.get_by_source_event(
            source_event_id,
            sample_memory_data["tenant_id"],
            sample_memory_data["user_id"],
        )

        assert [memory.id for memory in memories] == [expected.id]

    def test_get_valid_memories(self, db_session, sample_memory_data):
        """测试查询有效记忆"""
        repo = StructuredMemoryRepository(db_session)

        # 创建有效记忆
        valid_data = sample_memory_data.copy()
        valid_data["memory_id"] = uuid4()
        valid_memory = repo.create(**valid_data)

        # 创建已失效记忆
        invalid_data = sample_memory_data.copy()
        invalid_data["memory_id"] = uuid4()
        invalid_memory = repo.create(**invalid_data)
        repo.mark_invalid(invalid_memory.id)
        db_session.commit()

        # 查询有效记忆
        valid_memories = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
        )

        assert len(valid_memories) == 1
        assert valid_memories[0].id == valid_memory.id
        assert valid_memories[0].is_valid()

    def test_get_valid_memories_with_type_filter(self, db_session, sample_memory_data):
        """测试按类型过滤有效记忆"""
        repo = StructuredMemoryRepository(db_session)

        # 创建不同类型的记忆
        pref_data = sample_memory_data.copy()
        pref_data["memory_id"] = uuid4()
        pref_data["memory_type"] = "preference"
        repo.create(**pref_data)

        fact_data = sample_memory_data.copy()
        fact_data["memory_id"] = uuid4()
        fact_data["memory_type"] = "fact"
        repo.create(**fact_data)

        # 查询特定类型
        preferences = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            memory_type="preference",
        )

        assert len(preferences) == 1
        assert preferences[0].memory_type == "preference"

    def test_get_valid_memories_with_min_confidence(self, db_session, sample_memory_data):
        """测试按最低置信度过滤"""
        repo = StructuredMemoryRepository(db_session)

        # 创建高置信度记忆
        high_conf = sample_memory_data.copy()
        high_conf["memory_id"] = uuid4()
        high_conf["confidence"] = 0.9
        repo.create(**high_conf)

        # 创建低置信度记忆
        low_conf = sample_memory_data.copy()
        low_conf["memory_id"] = uuid4()
        low_conf["confidence"] = 0.5
        repo.create(**low_conf)

        # 查询置信度 >= 0.8 的记忆
        memories = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            min_confidence=0.8,
        )

        assert len(memories) == 1
        assert memories[0].confidence >= 0.8

    def test_get_valid_memories_isolated_by_agent_id(
        self, db_session, sample_memory_data
    ):
        repo = StructuredMemoryRepository(db_session)

        default_agent_data = sample_memory_data.copy()
        default_agent_data["memory_id"] = uuid4()
        default_agent_data["agent_id"] = "default"
        default_agent_data["content"] = "用户真实姓名是张三"
        default_agent_memory = repo.create(**default_agent_data)

        roleplay_agent_data = sample_memory_data.copy()
        roleplay_agent_data["memory_id"] = uuid4()
        roleplay_agent_data["agent_id"] = "roleplay-agent"
        roleplay_agent_data["content"] = "角色姓名是叶良辰"
        roleplay_agent_memory = repo.create(**roleplay_agent_data)

        default_agent_results = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            agent_id="default",
        )
        roleplay_agent_results = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            agent_id="roleplay-agent",
        )

        assert [memory.id for memory in default_agent_results] == [
            default_agent_memory.id
        ]
        assert [memory.id for memory in roleplay_agent_results] == [
            roleplay_agent_memory.id
        ]

    def test_get_memories_in_time_range(self, db_session, sample_memory_data):
        """测试查询时间范围内的记忆"""
        repo = StructuredMemoryRepository(db_session)

        # 创建记忆
        memory = repo.create(**sample_memory_data)

        # 查询时间范围
        start_time = datetime.utcnow() - timedelta(minutes=1)
        end_time = datetime.utcnow() + timedelta(minutes=1)

        memories = repo.get_memories_in_time_range(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
            start_time=start_time,
            end_time=end_time,
        )

        assert len(memories) == 1
        assert memories[0].id == memory.id

    def test_mark_invalid(self, db_session, sample_memory_data):
        """测试标记记忆失效"""
        repo = StructuredMemoryRepository(db_session)

        # 创建记忆
        memory = repo.create(**sample_memory_data)
        assert memory.valid_to is None

        # 标记失效
        repo.mark_invalid(memory.id)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(memory.id)
        assert fetched.valid_to is not None
        assert not fetched.is_valid()

    def test_update_recall_stats(self, db_session, sample_memory_data):
        """测试更新召回统计"""
        repo = StructuredMemoryRepository(db_session)

        # 创建记忆
        memory = repo.create(**sample_memory_data)
        assert memory.recall_count == 0
        assert memory.last_recalled_at is None

        # 更新召回统计
        repo.update_recall_stats(memory.id)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(memory.id)
        assert fetched.recall_count == 1
        assert fetched.last_recalled_at is not None

        # 再次更新
        repo.update_recall_stats(memory.id)
        db_session.commit()

        fetched = repo.get_by_id(memory.id)
        assert fetched.recall_count == 2

    def test_conflict_chain(self, db_session, sample_memory_data):
        """测试冲突链路追溯"""
        repo = StructuredMemoryRepository(db_session)

        # 创建初始记忆
        memory1_data = sample_memory_data.copy()
        memory1_data["memory_id"] = uuid4()
        memory1_data["content"] = "用户喜欢喝拿铁"
        memory1 = repo.create(**memory1_data)

        # 创建冲突记忆 (替代 memory1)
        memory2_data = sample_memory_data.copy()
        memory2_data["memory_id"] = uuid4()
        memory2_data["content"] = "用户喜欢喝美式"
        memory2_data["supersedes_id"] = memory1.id
        memory2 = repo.create(**memory2_data)

        # 标记 memory1 失效
        repo.mark_invalid(memory1.id)
        memory1.superseded_by_id = memory2.id
        db_session.commit()

        # 创建第三个记忆 (替代 memory2)
        memory3_data = sample_memory_data.copy()
        memory3_data["memory_id"] = uuid4()
        memory3_data["content"] = "用户喜欢喝卡布奇诺"
        memory3_data["supersedes_id"] = memory2.id
        memory3 = repo.create(**memory3_data)

        # 标记 memory2 失效
        repo.mark_invalid(memory2.id)
        memory2.superseded_by_id = memory3.id
        db_session.commit()

        # 获取冲突链路
        chain = repo.get_conflict_chain(memory2.id)

        assert len(chain) == 3
        assert chain[0].id == memory1.id
        assert chain[1].id == memory2.id
        assert chain[2].id == memory3.id

    def test_multi_user_isolation(self, db_session, sample_memory_data):
        """测试用户隔离"""
        repo = StructuredMemoryRepository(db_session)

        # 用户 A 的记忆
        data_a = sample_memory_data.copy()
        data_a["user_id"] = "user-a"
        data_a["memory_id"] = uuid4()
        repo.create(**data_a)

        # 用户 B 的记忆
        data_b = sample_memory_data.copy()
        data_b["user_id"] = "user-b"
        data_b["memory_id"] = uuid4()
        repo.create(**data_b)

        # 查询用户 A
        memories_a = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id="user-a",
        )

        # 查询用户 B
        memories_b = repo.get_valid_memories(
            tenant_id=sample_memory_data["tenant_id"],
            user_id="user-b",
        )

        assert len(memories_a) == 1
        assert len(memories_b) == 1
        assert memories_a[0].user_id == "user-a"
        assert memories_b[0].user_id == "user-b"


class TestStructuredMemoryRepositoryAsync:
    """StructuredMemoryRepository 异步测试类"""

    @pytest.mark.asyncio
    async def test_create_memory_async(self, async_db_session, sample_memory_data):
        """测试异步创建结构化记忆"""
        repo = StructuredMemoryRepository(async_db_session)

        memory = await repo.create_async(**sample_memory_data)

        assert memory.id is not None
        assert memory.memory_id == sample_memory_data["memory_id"]

    @pytest.mark.asyncio
    async def test_exists_for_source_event_async(
        self, async_db_session, sample_memory_data
    ):
        repo = StructuredMemoryRepository(async_db_session)
        source_event_id = uuid4()
        data = sample_memory_data.copy()
        data["source_event_ids"] = [source_event_id]
        await repo.create_async(**data)

        assert await repo.exists_for_source_event_async(source_event_id)
        assert not await repo.exists_for_source_event_async(uuid4())

    @pytest.mark.asyncio
    async def test_get_by_source_event_async_is_tenant_and_user_scoped(
        self, async_db_session, sample_memory_data
    ):
        repo = StructuredMemoryRepository(async_db_session)
        source_event_id = uuid4()
        expected_data = sample_memory_data.copy()
        expected_data["memory_id"] = uuid4()
        expected_data["source_event_ids"] = [source_event_id]
        expected = await repo.create_async(**expected_data)

        other_tenant_data = sample_memory_data.copy()
        other_tenant_data["memory_id"] = uuid4()
        other_tenant_data["tenant_id"] = "other-tenant"
        other_tenant_data["source_event_ids"] = [source_event_id]
        await repo.create_async(**other_tenant_data)

        memories = await repo.get_by_source_event_async(
            source_event_id,
            sample_memory_data["tenant_id"],
            sample_memory_data["user_id"],
        )

        assert [memory.id for memory in memories] == [expected.id]

    @pytest.mark.asyncio
    async def test_get_valid_memories_async(self, async_db_session, sample_memory_data):
        """测试异步查询有效记忆"""
        repo = StructuredMemoryRepository(async_db_session)

        # 创建记忆
        for _i in range(3):
            data = sample_memory_data.copy()
            data["memory_id"] = uuid4()
            await repo.create_async(**data)

        # 查询
        memories = await repo.get_valid_memories_async(
            tenant_id=sample_memory_data["tenant_id"],
            user_id=sample_memory_data["user_id"],
        )

        assert len(memories) == 3

    @pytest.mark.asyncio
    async def test_mark_invalid_async(self, async_db_session, sample_memory_data):
        """测试异步标记失效"""
        repo = StructuredMemoryRepository(async_db_session)

        memory = await repo.create_async(**sample_memory_data)
        await repo.mark_invalid_async(memory.id)
        await async_db_session.commit()

        fetched = await repo.get_by_id_async(memory.id)
        assert fetched.valid_to is not None
