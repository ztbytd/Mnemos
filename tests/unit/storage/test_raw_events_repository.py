"""RawEventRepository 单元测试"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from mnemos.storage.repositories.raw_events import RawEventRepository


class TestRawEventRepository:
    """RawEventRepository 测试类"""

    def test_create_event(self, db_session, sample_event_data):
        """测试创建原始事件"""
        repo = RawEventRepository(db_session)

        event = repo.create(**sample_event_data)

        assert event.id is not None
        assert event.event_id == sample_event_data["event_id"]
        assert event.tenant_id == sample_event_data["tenant_id"]
        assert event.user_id == sample_event_data["user_id"]
        assert event.event_type == sample_event_data["event_type"]
        assert event.content == sample_event_data["content"]

    def test_create_idempotent(self, db_session, sample_event_data):
        """测试幂等性 - 相同 event_id 不会重复创建"""
        repo = RawEventRepository(db_session)

        event1 = repo.create(**sample_event_data)
        event2 = repo.create(**sample_event_data)

        assert event1.id == event2.id
        assert event1.event_id == event2.event_id

    def test_same_event_id_cannot_cross_tenant_or_change_payload(
        self, db_session, sample_event_data
    ):
        """幂等键不能被另一租户复用，也不能对应两个不同事件。"""
        repo = RawEventRepository(db_session)
        repo.create(**sample_event_data)

        conflicting = {**sample_event_data, "tenant_id": "other-tenant"}
        with pytest.raises(ValueError, match="event_id 已存在"):
            repo.create(**conflicting)

        conflicting = {**sample_event_data, "content": {"text": "不同内容"}}
        with pytest.raises(ValueError, match="event_id 已存在"):
            repo.create(**conflicting)

    def test_get_by_event_id(self, db_session, sample_event_data):
        """测试根据 event_id 查询"""
        repo = RawEventRepository(db_session)

        created = repo.create(**sample_event_data)
        fetched = repo.get_by_event_id(sample_event_data["event_id"])

        assert fetched is not None
        assert fetched.id == created.id

    def test_get_by_event_id_not_found(self, db_session):
        """测试查询不存在的 event_id"""
        repo = RawEventRepository(db_session)

        fetched = repo.get_by_event_id(uuid4())

        assert fetched is None

    def test_get_by_user(self, db_session, sample_event_data):
        """测试按用户查询事件"""
        repo = RawEventRepository(db_session)

        # 创建多个事件
        for i in range(5):
            data = sample_event_data.copy()
            data["event_id"] = uuid4()
            data["content"] = {"text": f"消息 {i}"}
            repo.create(**data)

        # 查询
        events = repo.get_by_user(
            tenant_id=sample_event_data["tenant_id"],
            user_id=sample_event_data["user_id"],
            limit=10,
        )

        assert len(events) == 5

    def test_get_by_user_with_time_range(self, db_session, sample_event_data):
        """测试按时间范围查询事件"""
        repo = RawEventRepository(db_session)

        # 创建事件
        event = repo.create(**sample_event_data)

        # 查询 (时间范围包含刚创建的事件)
        start_time = datetime.utcnow() - timedelta(minutes=1)
        end_time = datetime.utcnow() + timedelta(minutes=1)

        events = repo.get_by_user(
            tenant_id=sample_event_data["tenant_id"],
            user_id=sample_event_data["user_id"],
            start_time=start_time,
            end_time=end_time,
        )

        assert len(events) == 1
        assert events[0].id == event.id

    def test_get_by_event_ids(self, db_session, sample_event_data):
        """测试批量查询事件"""
        repo = RawEventRepository(db_session)

        # 创建多个事件
        event_ids = []
        for i in range(3):
            data = sample_event_data.copy()
            data["event_id"] = uuid4()
            event = repo.create(**data)
            event_ids.append(event.event_id)

        # 批量查询
        events = repo.get_by_event_ids(event_ids)

        assert len(events) == 3

    def test_count_by_user(self, db_session, sample_event_data):
        """测试统计用户事件数量"""
        repo = RawEventRepository(db_session)

        # 创建多个事件
        for i in range(7):
            data = sample_event_data.copy()
            data["event_id"] = uuid4()
            repo.create(**data)

        # 统计
        count = repo.count_by_user(
            tenant_id=sample_event_data["tenant_id"],
            user_id=sample_event_data["user_id"],
        )

        assert count == 7

    def test_multi_tenant_isolation(self, db_session, sample_event_data):
        """测试多租户隔离"""
        repo = RawEventRepository(db_session)

        # 租户 A 的事件
        data_a = sample_event_data.copy()
        data_a["tenant_id"] = "tenant-a"
        data_a["event_id"] = uuid4()
        repo.create(**data_a)

        # 租户 B 的事件
        data_b = sample_event_data.copy()
        data_b["tenant_id"] = "tenant-b"
        data_b["event_id"] = uuid4()
        repo.create(**data_b)

        # 查询租户 A
        events_a = repo.get_by_user(
            tenant_id="tenant-a",
            user_id=sample_event_data["user_id"],
        )

        # 查询租户 B
        events_b = repo.get_by_user(
            tenant_id="tenant-b",
            user_id=sample_event_data["user_id"],
        )

        assert len(events_a) == 1
        assert len(events_b) == 1
        assert events_a[0].tenant_id == "tenant-a"
        assert events_b[0].tenant_id == "tenant-b"


class TestRawEventRepositoryAsync:
    """RawEventRepository 异步测试类"""

    @pytest.mark.asyncio
    async def test_create_event_async(self, async_db_session, sample_event_data):
        """测试异步创建原始事件"""
        repo = RawEventRepository(async_db_session)

        event = await repo.create_async(**sample_event_data)

        assert event.id is not None
        assert event.event_id == sample_event_data["event_id"]

    @pytest.mark.asyncio
    async def test_get_by_event_id_async(self, async_db_session, sample_event_data):
        """测试异步根据 event_id 查询"""
        repo = RawEventRepository(async_db_session)

        created = await repo.create_async(**sample_event_data)
        fetched = await repo.get_by_event_id_async(sample_event_data["event_id"])

        assert fetched is not None
        assert fetched.id == created.id

    @pytest.mark.asyncio
    async def test_get_by_user_async(self, async_db_session, sample_event_data):
        """测试异步按用户查询事件"""
        repo = RawEventRepository(async_db_session)

        # 创建多个事件
        for i in range(3):
            data = sample_event_data.copy()
            data["event_id"] = uuid4()
            await repo.create_async(**data)

        # 查询
        events = await repo.get_by_user_async(
            tenant_id=sample_event_data["tenant_id"],
            user_id=sample_event_data["user_id"],
        )

        assert len(events) == 3
