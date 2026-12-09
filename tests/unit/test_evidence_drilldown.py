"""测试证据链下钻功能

测试 EvidenceAssembler 的增强功能:
- 上下文窗口检索
- 批量检索优化
- 完整冲突链路追溯
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    SourceEventDetail,
    ConflictChainNode,
)
from mnemos.storage.models import RawEvent, StructuredMemory
from mnemos.storage.repositories import RawEventRepository, StructuredMemoryRepository


@pytest.fixture
def evidence_assembler(db_session):
    """创建证据链组装器实例"""
    return EvidenceAssembler(db_session)


@pytest.fixture
def sample_events(db_session):
    """创建示例原始事件"""
    repo = RawEventRepository(db_session)
    tenant_id = "test_tenant"
    user_id = "test_user"
    base_time = datetime.utcnow()

    events = []
    for i in range(5):
        event = repo.create(
            event_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            event_type="message",
            content={
                "role": "user" if i % 2 == 0 else "assistant",
                "text": f"这是第 {i+1} 条消息",
            },
            metadata={"index": i},
        )
        # 手动设置创建时间以测试时序
        event.created_at = base_time + timedelta(minutes=i)
        events.append(event)

    db_session.commit()
    return events


@pytest.fixture
def sample_memory_with_sources(db_session, sample_events):
    """创建带源事件的示例记忆"""
    repo = StructuredMemoryRepository(db_session)

    # 使用中间的事件作为源事件
    source_event = sample_events[2]

    memory = repo.create(
        memory_id=uuid4(),
        tenant_id="test_tenant",
        user_id="test_user",
        memory_type="fact",
        content="用户喜欢编程",
        source_event_ids=[source_event.event_id],
        confidence=0.9,
        valid_from=datetime.utcnow(),
    )

    db_session.commit()
    return memory, source_event


class TestSourceEventsWithContext:
    """测试源事件上下文检索"""

    def test_get_source_events_with_context(
        self, evidence_assembler, sample_memory_with_sources, sample_events
    ):
        """测试获取源事件及上下文"""
        memory, source_event = sample_memory_with_sources

        # 获取源事件及上下文（前后各 2 条）
        source_details = evidence_assembler.get_source_events_with_context(
            event_ids=[source_event.event_id],
            context_window=2,
        )

        assert len(source_details) == 1
        detail = source_details[0]

        # 验证源事件本身
        assert detail.event_id == str(source_event.event_id)
        assert detail.event_type == "message"
        assert detail.content["text"] == "这是第 3 条消息"

        # 验证上下文（前 2 条 + 后 2 条 = 4 条）
        assert detail.context is not None
        assert len(detail.context) == 4

        # 验证上下文顺序和内容
        context_texts = [ctx["content"]["text"] for ctx in detail.context]
        expected_texts = ["这是第 1 条消息", "这是第 2 条消息", "这是第 4 条消息", "这是第 5 条消息"]
        assert context_texts == expected_texts

    def test_get_source_events_with_no_context(
        self, evidence_assembler, sample_memory_with_sources, db_session
    ):
        """测试窗口大小为 0 时不返回上下文"""
        memory, source_event = sample_memory_with_sources

        source_details = evidence_assembler.get_source_events_with_context(
            event_ids=[source_event.event_id],
            context_window=0,
        )

        assert len(source_details) == 1
        detail = source_details[0]

        # 没有上下文
        assert detail.context is None or len(detail.context) == 0

    def test_context_excludes_events_from_other_agent_ids(
        self, db_session, evidence_assembler
    ):
        repo = RawEventRepository(db_session)
        common = {
            "tenant_id": "space-tenant",
            "user_id": "space-user",
            "event_type": "message",
        }
        before = repo.create(
            event_id=uuid4(),
            agent_id="default",
            content={"text": "个人前文"},
            **common,
        )
        source = repo.create(
            event_id=uuid4(),
            agent_id="default",
            content={"text": "个人来源"},
            **common,
        )
        repo.create(
            event_id=uuid4(),
            agent_id="roleplay-agent",
            content={"text": "角色设定不应出现"},
            **common,
        )
        after = repo.create(
            event_id=uuid4(),
            agent_id="default",
            content={"text": "个人后文"},
            **common,
        )
        db_session.commit()

        detail = evidence_assembler.get_source_events_with_context(
            event_ids=[source.event_id],
            context_window=2,
        )[0]

        assert detail.context is not None
        assert [item["event_id"] for item in detail.context] == [
            str(before.event_id),
            str(after.event_id),
        ]

    def test_get_source_events_at_boundary(self, db_session, evidence_assembler):
        """测试边界情况：第一条和最后一条消息"""
        repo = RawEventRepository(db_session)
        tenant_id = "test_tenant_2"
        user_id = "test_user_2"

        # 创建 3 条事件
        events = []
        for i in range(3):
            event = repo.create(
                event_id=uuid4(),
                tenant_id=tenant_id,
                user_id=user_id,
                event_type="message",
                content={"text": f"消息 {i+1}"},
            )
            events.append(event)

        db_session.commit()

        # 测试第一条消息（只有后续上下文）
        first_details = evidence_assembler.get_source_events_with_context(
            event_ids=[events[0].event_id],
            context_window=2,
        )
        assert len(first_details[0].context) == 2  # 只有后 2 条

        # 测试最后一条消息（只有前置上下文）
        last_details = evidence_assembler.get_source_events_with_context(
            event_ids=[events[2].event_id],
            context_window=2,
        )
        assert len(last_details[0].context) == 2  # 只有前 2 条


class TestBatchGetSourceEvents:
    """测试批量获取源事件"""

    def test_batch_get_source_events(self, evidence_assembler, sample_events):
        """测试批量获取多个记忆的源事件"""
        # 模拟多个记忆的源事件 ID 列表
        event_ids_list = [
            [sample_events[0].event_id, sample_events[1].event_id],
            [sample_events[2].event_id],
            [sample_events[3].event_id, sample_events[4].event_id],
        ]

        event_map = evidence_assembler.batch_get_source_events(
            event_ids_list, "test_tenant", "test_user", "default"
        )

        # 验证返回了所有唯一事件
        assert len(event_map) == 5

        # 验证每个事件的内容
        for event in sample_events:
            assert str(event.event_id) in event_map
            detail = event_map[str(event.event_id)]
            assert detail.event_type == "message"

    def test_batch_get_with_duplicates(self, evidence_assembler, sample_events):
        """测试批量获取时自动去重"""
        # 包含重复的事件 ID
        event_ids_list = [
            [sample_events[0].event_id, sample_events[1].event_id],
            [sample_events[0].event_id],  # 重复
            [sample_events[1].event_id],  # 重复
        ]

        event_map = evidence_assembler.batch_get_source_events(
            event_ids_list, "test_tenant", "test_user", "default"
        )

        # 自动去重，只返回 2 个唯一事件
        assert len(event_map) == 2

    def test_batch_get_empty_list(self, evidence_assembler):
        """测试空列表"""
        event_map = evidence_assembler.batch_get_source_events(
            [], "test_tenant", "test_user", "default"
        )
        assert len(event_map) == 0


class TestConflictChainTracing:
    """测试冲突链路追溯"""

    @pytest.fixture
    def conflict_chain_memories(self, db_session):
        """创建冲突链路的记忆"""
        repo = StructuredMemoryRepository(db_session)
        tenant_id = "test_tenant_3"
        user_id = "test_user_3"
        base_time = datetime.utcnow()

        # 创建 4 个互相替代的记忆
        memories = []

        # 第一个记忆（最旧）
        m1 = repo.create(
            memory_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            memory_type="preference",
            content="用户喜欢 Python",
            source_event_ids=[uuid4()],
            confidence=0.8,
            valid_from=base_time,
            valid_to=base_time + timedelta(days=1),  # 已失效
        )
        memories.append(m1)

        # 第二个记忆（替代第一个）
        m2 = repo.create(
            memory_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            memory_type="preference",
            content="用户喜欢 JavaScript",
            source_event_ids=[uuid4()],
            confidence=0.85,
            valid_from=base_time + timedelta(days=1),
            valid_to=base_time + timedelta(days=2),  # 已失效
            supersedes_id=m1.id,
        )
        m1.superseded_by_id = m2.id
        memories.append(m2)

        # 第三个记忆（替代第二个）
        m3 = repo.create(
            memory_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            memory_type="preference",
            content="用户喜欢 TypeScript",
            source_event_ids=[uuid4()],
            confidence=0.9,
            valid_from=base_time + timedelta(days=2),
            valid_to=base_time + timedelta(days=3),  # 已失效
            supersedes_id=m2.id,
        )
        m2.superseded_by_id = m3.id
        memories.append(m3)

        # 第四个记忆（当前有效，替代第三个）
        m4 = repo.create(
            memory_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            memory_type="preference",
            content="用户喜欢 Rust",
            source_event_ids=[uuid4()],
            confidence=0.95,
            valid_from=base_time + timedelta(days=3),
            supersedes_id=m3.id,
        )
        m3.superseded_by_id = m4.id
        memories.append(m4)

        db_session.commit()
        return memories

    def test_trace_full_chain_both_directions(
        self, evidence_assembler, conflict_chain_memories
    ):
        """测试追溯完整冲突链路（双向）"""
        # 从中间的记忆（m3）开始追溯
        m3 = conflict_chain_memories[2]

        nodes = evidence_assembler.trace_full_conflict_chain(
            memory=m3,
            direction="both",
        )

        # 应该返回所有 4 个节点
        assert len(nodes) == 4

        # 验证顺序（从旧到新）
        contents = [node.content for node in nodes]
        expected_contents = [
            "用户喜欢 Python",
            "用户喜欢 JavaScript",
            "用户喜欢 TypeScript",
            "用户喜欢 Rust",
        ]
        assert contents == expected_contents

    def test_trace_backward_only(
        self, evidence_assembler, conflict_chain_memories
    ):
        """测试只向后追溯"""
        m3 = conflict_chain_memories[2]

        nodes = evidence_assembler.trace_full_conflict_chain(
            memory=m3,
            direction="backward",
        )

        # 应该返回 3 个节点（m1, m2, m3）
        assert len(nodes) == 3

        contents = [node.content for node in nodes]
        expected_contents = [
            "用户喜欢 Python",
            "用户喜欢 JavaScript",
            "用户喜欢 TypeScript",
        ]
        assert contents == expected_contents

    def test_trace_forward_only(
        self, evidence_assembler, conflict_chain_memories
    ):
        """测试只向前追溯"""
        m2 = conflict_chain_memories[1]

        nodes = evidence_assembler.trace_full_conflict_chain(
            memory=m2,
            direction="forward",
        )

        # 应该返回 3 个节点（m2, m3, m4）
        assert len(nodes) == 3

        contents = [node.content for node in nodes]
        expected_contents = [
            "用户喜欢 JavaScript",
            "用户喜欢 TypeScript",
            "用户喜欢 Rust",
        ]
        assert contents == expected_contents

    def test_trace_no_conflicts(self, evidence_assembler, sample_memory_with_sources):
        """测试没有冲突的记忆"""
        memory, _ = sample_memory_with_sources

        nodes = evidence_assembler.trace_full_conflict_chain(
            memory=memory,
            direction="both",
        )

        # 只返回当前记忆本身
        assert len(nodes) == 1
        assert nodes[0].content == memory.content
