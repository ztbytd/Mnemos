"""ExtractionQueueRepository 单元测试"""

from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from mnemos.storage.repositories.extraction_queue import ExtractionQueueRepository


class TestExtractionQueueRepository:
    """ExtractionQueueRepository 测试类"""

    def test_enqueue_task(self, db_session, sample_queue_data):
        """测试任务入队"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)

        assert task.id is not None
        assert task.event_id == sample_queue_data["event_id"]
        assert task.tenant_id == sample_queue_data["tenant_id"]
        assert task.user_id == sample_queue_data["user_id"]
        assert task.status == "pending"
        assert task.retry_count == 0

    def test_get_by_event_id(self, db_session, sample_queue_data):
        """测试根据 event_id 查询任务"""
        repo = ExtractionQueueRepository(db_session)

        created = repo.enqueue(**sample_queue_data)
        fetched = repo.get_by_event_id(sample_queue_data["event_id"])

        assert fetched is not None
        assert fetched.id == created.id

    def test_update_existing_task(self, db_session, sample_queue_data):
        """任务对象的状态修改可以通过仓储安全持久化。"""
        repo = ExtractionQueueRepository(db_session)
        task = repo.enqueue(**sample_queue_data)

        task.status = "processing"
        task.error_message = None
        repo.update(task)
        db_session.commit()

        db_session.expire_all()
        assert repo.get_by_id(task.id).status == "processing"

    def test_get_next_pending(self, db_session, sample_queue_data):
        """测试获取下一个待处理任务"""
        repo = ExtractionQueueRepository(db_session)

        # 创建多个任务
        for i in range(3):
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            data["priority"] = i
            repo.enqueue(**data)

        # 获取下一个任务 (应该是优先级最高的)
        next_task = repo.get_next_pending()

        assert next_task is not None
        assert next_task.priority == 2  # 最高优先级

    def test_get_next_pending_by_user(self, db_session, sample_queue_data):
        """测试按用户获取下一个待处理任务"""
        repo = ExtractionQueueRepository(db_session)

        # 用户 A 的任务
        data_a = sample_queue_data.copy()
        data_a["user_id"] = "user-a"
        data_a["event_id"] = uuid4()
        task_a = repo.enqueue(**data_a)

        # 用户 B 的任务
        data_b = sample_queue_data.copy()
        data_b["user_id"] = "user-b"
        data_b["event_id"] = uuid4()
        repo.enqueue(**data_b)

        # 获取用户 A 的下一个任务
        next_task = repo.get_next_pending(user_id="user-a")

        assert next_task is not None
        assert next_task.id == task_a.id
        assert next_task.user_id == "user-a"

    def test_mark_processing(self, db_session, sample_queue_data):
        """测试标记任务为处理中"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)
        assert task.status == "pending"
        assert task.started_at is None

        # 标记为处理中
        repo.mark_processing(task.id)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(task.id)
        assert fetched.status == "processing"
        assert fetched.started_at is not None

    def test_mark_completed(self, db_session, sample_queue_data):
        """测试标记任务为已完成"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)
        repo.mark_processing(task.id)

        # 标记为已完成
        repo.mark_completed(task.id)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(task.id)
        assert fetched.status == "completed"
        assert fetched.completed_at is not None

    def test_mark_failed_with_retry(self, db_session, sample_queue_data):
        """测试标记任务失败并重试"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)
        repo.mark_processing(task.id)

        # 第一次失败
        repo.mark_failed(task.id, error_message="测试错误", can_retry=True)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(task.id)
        assert fetched.status == "pending"  # 重试,重置为 pending
        assert fetched.retry_count == 1
        assert fetched.error_message == "测试错误"
        assert fetched.started_at is None  # 重试时重置

    def test_mark_failed_exceed_max_retries(self, db_session, sample_queue_data):
        """测试失败超过最大重试次数"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)

        # 连续失败 4 次 (超过 max_retries=3)
        for i in range(4):
            repo.mark_processing(task.id)
            db_session.commit()
            repo.mark_failed(task.id, error_message=f"错误 {i}", can_retry=True)
            db_session.commit()

        # 验证
        fetched = repo.get_by_id(task.id)
        assert fetched.status == "failed"  # 超过最大重试次数,标记为 failed
        assert fetched.retry_count == 4
        assert fetched.completed_at is not None

    def test_mark_failed_no_retry(self, db_session, sample_queue_data):
        """测试标记任务失败且不重试"""
        repo = ExtractionQueueRepository(db_session)

        task = repo.enqueue(**sample_queue_data)
        repo.mark_processing(task.id)

        # 失败且不重试
        repo.mark_failed(task.id, error_message="致命错误", can_retry=False)
        db_session.commit()

        # 验证
        fetched = repo.get_by_id(task.id)
        assert fetched.status == "failed"
        assert fetched.retry_count == 1
        assert fetched.completed_at is not None

    def test_get_pending_count(self, db_session, sample_queue_data):
        """测试获取待处理任务数量"""
        repo = ExtractionQueueRepository(db_session)

        # 创建多个任务
        for i in range(5):
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            repo.enqueue(**data)

        # 标记其中 2 个为已完成
        tasks = repo.get_next_pending()
        repo.mark_processing(tasks.id)
        repo.mark_completed(tasks.id)
        db_session.commit()

        tasks = repo.get_next_pending()
        repo.mark_processing(tasks.id)
        repo.mark_completed(tasks.id)
        db_session.commit()

        # 统计待处理数量
        count = repo.get_pending_count()

        assert count == 3

    def test_get_pending_count_by_user(self, db_session, sample_queue_data):
        """测试按用户统计待处理任务数量"""
        repo = ExtractionQueueRepository(db_session)

        # 用户 A 的任务
        for i in range(3):
            data = sample_queue_data.copy()
            data["user_id"] = "user-a"
            data["event_id"] = uuid4()
            repo.enqueue(**data)

        # 用户 B 的任务
        for i in range(2):
            data = sample_queue_data.copy()
            data["user_id"] = "user-b"
            data["event_id"] = uuid4()
            repo.enqueue(**data)

        # 统计
        count_a = repo.get_pending_count(user_id="user-a")
        count_b = repo.get_pending_count(user_id="user-b")

        assert count_a == 3
        assert count_b == 2

    def test_get_failed_tasks(self, db_session, sample_queue_data):
        """测试获取失败任务列表"""
        repo = ExtractionQueueRepository(db_session)

        # 创建并失败多个任务
        for i in range(3):
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            task = repo.enqueue(**data)
            repo.mark_processing(task.id)
            repo.mark_failed(task.id, error_message=f"错误 {i}", can_retry=False)
            db_session.commit()

        # 获取失败任务
        failed_tasks = repo.get_failed_tasks()

        assert len(failed_tasks) == 3
        assert all(t.status == "failed" for t in failed_tasks)

    def test_delete_completed_tasks(self, db_session, sample_queue_data):
        """测试删除已完成的任务"""
        repo = ExtractionQueueRepository(db_session)

        # 创建并完成多个任务
        for i in range(3):
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            task = repo.enqueue(**data)
            repo.mark_processing(task.id)
            repo.mark_completed(task.id)
            db_session.commit()

        # 创建待处理任务
        data = sample_queue_data.copy()
        data["event_id"] = uuid4()
        repo.enqueue(**data)

        # 删除已完成的任务
        deleted_count = repo.delete_completed_tasks()
        db_session.commit()

        assert deleted_count == 3

        # 验证待处理任务仍然存在
        pending_count = repo.get_pending_count()
        assert pending_count == 1

    def test_priority_ordering(self, db_session, sample_queue_data):
        """测试优先级排序"""
        repo = ExtractionQueueRepository(db_session)

        # 创建不同优先级的任务
        priorities = [1, 3, 0, 2]
        for priority in priorities:
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            data["priority"] = priority
            repo.enqueue(**data)

        # 获取任务 (应该按优先级从高到低)
        task1 = repo.get_next_pending()
        assert task1.priority == 3

        repo.mark_processing(task1.id)
        db_session.commit()

        task2 = repo.get_next_pending()
        assert task2.priority == 2


class TestExtractionQueueRepositoryAsync:
    """ExtractionQueueRepository 异步测试类"""

    @pytest.mark.asyncio
    async def test_enqueue_async(self, async_db_session, sample_queue_data):
        """测试异步任务入队"""
        repo = ExtractionQueueRepository(async_db_session)

        task = await repo.enqueue_async(**sample_queue_data)

        assert task.id is not None
        assert task.event_id == sample_queue_data["event_id"]

    @pytest.mark.asyncio
    async def test_update_existing_task_async(
        self, async_db_session, sample_queue_data
    ):
        repo = ExtractionQueueRepository(async_db_session)
        task = await repo.enqueue_async(**sample_queue_data)

        task.status = "processing"
        await repo.update_async(task)
        await async_db_session.commit()

        fetched = await repo.get_by_id_async(task.id)
        assert fetched.status == "processing"

    @pytest.mark.asyncio
    async def test_get_next_pending_async(self, async_db_session, sample_queue_data):
        """测试异步获取下一个待处理任务"""
        repo = ExtractionQueueRepository(async_db_session)

        # 创建任务
        for i in range(3):
            data = sample_queue_data.copy()
            data["event_id"] = uuid4()
            await repo.enqueue_async(**data)

        # 获取下一个任务
        next_task = await repo.get_next_pending_async()

        assert next_task is not None

    @pytest.mark.asyncio
    async def test_mark_completed_async(self, async_db_session, sample_queue_data):
        """测试异步标记任务完成"""
        repo = ExtractionQueueRepository(async_db_session)

        task = await repo.enqueue_async(**sample_queue_data)
        await repo.mark_processing_async(task.id)
        await repo.mark_completed_async(task.id)
        await async_db_session.commit()

        fetched = await repo.get_by_id_async(task.id)
        assert fetched.status == "completed"
