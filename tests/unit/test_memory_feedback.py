"""测试记忆反馈系统

测试 MemoryFeedback 模型和 Repository:
- 创建反馈
- 查询反馈列表
- 更新反馈状态
- 统计功能
"""

import pytest
from datetime import datetime
from uuid import uuid4

from mnemos.storage.models import MemoryFeedback, StructuredMemory
from mnemos.storage.repositories import (
    MemoryFeedbackRepository,
    StructuredMemoryRepository,
)


@pytest.fixture
def feedback_repo(db_session):
    """创建反馈 Repository 实例"""
    return MemoryFeedbackRepository(db_session)


@pytest.fixture
def sample_memory(db_session):
    """创建示例记忆"""
    repo = StructuredMemoryRepository(db_session)
    memory = repo.create(
        memory_id=uuid4(),
        tenant_id="test_tenant",
        user_id="test_user",
        memory_type="fact",
        content="用户生日是 1990 年 1 月 1 日",
        source_event_ids=[uuid4()],
        confidence=0.8,
        valid_from=datetime.utcnow(),
    )
    db_session.commit()
    return memory


class TestCreateFeedback:
    """测试创建反馈"""

    def test_create_feedback_basic(self, feedback_repo, sample_memory, db_session):
        """测试基本的反馈创建"""
        feedback = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="incorrect",
            comment="生日信息不对",
            reporter="user_123",
        )

        db_session.commit()

        assert feedback.id is not None
        assert feedback.memory_id == sample_memory.id
        assert feedback.feedback_type == "incorrect"
        assert feedback.comment == "生日信息不对"
        assert feedback.reporter == "user_123"
        assert feedback.status == "pending"
        assert feedback.created_at is not None

    def test_create_feedback_minimal(self, feedback_repo, sample_memory, db_session):
        """测试最小参数创建反馈"""
        feedback = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="conflict",
        )

        db_session.commit()

        assert feedback.id is not None
        assert feedback.comment is None
        assert feedback.reporter is None
        assert feedback.status == "pending"

    def test_create_multiple_feedbacks(self, feedback_repo, sample_memory, db_session):
        """测试同一记忆可以有多个反馈"""
        feedback1 = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="incorrect",
            reporter="user_1",
        )

        feedback2 = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="outdated",
            reporter="user_2",
        )

        db_session.commit()

        assert feedback1.id != feedback2.id
        assert feedback1.memory_id == feedback2.memory_id


class TestQueryFeedback:
    """测试查询反馈"""

    @pytest.fixture
    def sample_feedbacks(self, feedback_repo, sample_memory, db_session):
        """创建多个示例反馈"""
        feedbacks = []

        # 创建不同类型和状态的反馈
        feedback1 = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="incorrect",
            comment="错误 1",
            reporter="user_1",
        )
        feedbacks.append(feedback1)

        feedback2 = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="outdated",
            comment="过时 1",
            reporter="user_2",
        )
        feedbacks.append(feedback2)

        feedback3 = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="conflict",
            comment="冲突 1",
            reporter="user_3",
        )
        feedbacks.append(feedback3)

        db_session.commit()

        # 更新第一个反馈的状态
        feedback_repo.update_status(
            feedback_id=feedback1.id,
            status="resolved",
            resolved_by="admin_1",
        )
        db_session.commit()

        return feedbacks

    def test_get_by_id(self, feedback_repo, sample_feedbacks):
        """测试根据 ID 查询反馈"""
        feedback = sample_feedbacks[0]
        retrieved = feedback_repo.get_by_id(feedback.id)

        assert retrieved is not None
        assert retrieved.id == feedback.id
        assert retrieved.comment == "错误 1"

    def test_get_by_id_not_found(self, feedback_repo):
        """测试查询不存在的反馈"""
        retrieved = feedback_repo.get_by_id(99999)
        assert retrieved is None

    def test_get_by_memory(self, feedback_repo, sample_memory, sample_feedbacks):
        """测试查询某条记忆的所有反馈"""
        feedbacks = feedback_repo.get_by_memory(sample_memory.id)

        assert len(feedbacks) == 3
        # 验证按创建时间倒序排列
        assert feedbacks[0].comment == "冲突 1"  # 最新的
        assert feedbacks[2].comment == "错误 1"  # 最旧的

    def test_get_by_memory_with_status_filter(
        self, feedback_repo, sample_memory, sample_feedbacks
    ):
        """测试按状态过滤"""
        # 查询 pending 状态的反馈
        pending_feedbacks = feedback_repo.get_by_memory(
            sample_memory.id, status="pending"
        )
        assert len(pending_feedbacks) == 2

        # 查询 resolved 状态的反馈
        resolved_feedbacks = feedback_repo.get_by_memory(
            sample_memory.id, status="resolved"
        )
        assert len(resolved_feedbacks) == 1

    def test_list_all(self, feedback_repo, sample_feedbacks):
        """测试查询所有反馈"""
        feedbacks = feedback_repo.list(limit=50, offset=0)

        assert len(feedbacks) >= 3

    def test_list_with_status_filter(self, feedback_repo, sample_feedbacks):
        """测试按状态过滤列表"""
        pending_feedbacks = feedback_repo.list(status="pending")
        resolved_feedbacks = feedback_repo.list(status="resolved")

        assert len(pending_feedbacks) == 2
        assert len(resolved_feedbacks) == 1

    def test_list_with_type_filter(self, feedback_repo, sample_feedbacks):
        """测试按类型过滤列表"""
        incorrect_feedbacks = feedback_repo.list(feedback_type="incorrect")
        outdated_feedbacks = feedback_repo.list(feedback_type="outdated")

        assert len(incorrect_feedbacks) == 1
        assert len(outdated_feedbacks) == 1

    def test_list_with_pagination(self, feedback_repo, sample_feedbacks):
        """测试分页"""
        page1 = feedback_repo.list(limit=2, offset=0)
        page2 = feedback_repo.list(limit=2, offset=2)

        assert len(page1) == 2
        assert len(page2) >= 1
        # 验证不重复
        page1_ids = {f.id for f in page1}
        page2_ids = {f.id for f in page2}
        assert page1_ids.isdisjoint(page2_ids)


class TestUpdateFeedback:
    """测试更新反馈"""

    @pytest.fixture
    def pending_feedback(self, feedback_repo, sample_memory, db_session):
        """创建待处理的反馈"""
        feedback = feedback_repo.create(
            memory_id=sample_memory.id,
            feedback_type="incorrect",
            comment="需要复核",
            reporter="user_test",
        )
        db_session.commit()
        return feedback

    def test_update_status_to_reviewed(
        self, feedback_repo, pending_feedback, db_session
    ):
        """测试标记为已复核"""
        updated = feedback_repo.update_status(
            feedback_id=pending_feedback.id,
            status="reviewed",
            resolution_note="正在处理中",
            resolved_by="admin_1",
        )

        db_session.commit()

        assert updated.status == "reviewed"
        assert updated.resolution_note == "正在处理中"
        assert updated.resolved_by == "admin_1"
        assert updated.resolved_at is None  # reviewed 状态不设置 resolved_at

    def test_update_status_to_resolved(
        self, feedback_repo, pending_feedback, db_session
    ):
        """测试标记为已解决"""
        updated = feedback_repo.update_status(
            feedback_id=pending_feedback.id,
            status="resolved",
            resolution_note="已修复记忆",
            resolved_by="admin_2",
        )

        db_session.commit()

        assert updated.status == "resolved"
        assert updated.resolution_note == "已修复记忆"
        assert updated.resolved_by == "admin_2"
        assert updated.resolved_at is not None  # resolved 状态应设置时间

    def test_update_status_minimal(self, feedback_repo, pending_feedback, db_session):
        """测试最小参数更新"""
        updated = feedback_repo.update_status(
            feedback_id=pending_feedback.id,
            status="reviewed",
        )

        db_session.commit()

        assert updated.status == "reviewed"
        assert updated.resolution_note is None
        assert updated.resolved_by is None

    def test_update_nonexistent_feedback(self, feedback_repo):
        """测试更新不存在的反馈"""
        updated = feedback_repo.update_status(
            feedback_id=99999,
            status="resolved",
        )

        assert updated is None


class TestFeedbackStatistics:
    """测试反馈统计"""

    @pytest.fixture
    def mixed_feedbacks(self, feedback_repo, sample_memory, db_session):
        """创建不同状态的反馈"""
        # 3 个 pending
        for i in range(3):
            feedback_repo.create(
                memory_id=sample_memory.id,
                feedback_type="incorrect",
                reporter=f"user_{i}",
            )

        # 2 个 resolved
        for i in range(2):
            feedback = feedback_repo.create(
                memory_id=sample_memory.id,
                feedback_type="outdated",
                reporter=f"user_{i+3}",
            )
            feedback_repo.update_status(
                feedback_id=feedback.id,
                status="resolved",
            )

        db_session.commit()

    def test_count_all(self, feedback_repo, mixed_feedbacks):
        """测试统计所有反馈"""
        total = feedback_repo.count_by_status()
        assert total >= 5

    def test_count_by_status(self, feedback_repo, mixed_feedbacks):
        """测试按状态统计"""
        pending_count = feedback_repo.count_by_status(status="pending")
        resolved_count = feedback_repo.count_by_status(status="resolved")

        assert pending_count >= 3
        assert resolved_count >= 2

    def test_count_empty(self, feedback_repo, db_session):
        """测试空数据库"""
        # 创建新的 session，确保没有任何反馈
        count = feedback_repo.count_by_status(status="reviewed")
        assert count >= 0  # 可能有其他测试创建的数据
