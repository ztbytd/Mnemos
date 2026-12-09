"""测试管理员 API

测试证据链下钻和复核工作流的完整 API:
- 创建反馈
- 查询反馈列表
- 查看记忆源事件
- 查看冲突链路
- 处理反馈
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from mnemos.storage.repositories import (
    StructuredMemoryRepository,
    RawEventRepository,
    MemoryFeedbackRepository,
)


@pytest.fixture
def sample_memory_with_context(db_session):
    """创建带上下文的示例记忆"""
    raw_repo = RawEventRepository(db_session)
    memory_repo = StructuredMemoryRepository(db_session)

    tenant_id = "test_tenant"
    user_id = "test_user"

    # 创建一系列原始事件
    events = []
    for i in range(5):
        event = raw_repo.create(
            event_id=uuid4(),
            tenant_id=tenant_id,
            user_id=user_id,
            session_id="test-session",
            event_type="message",
            content={
                "role": "user" if i % 2 == 0 else "assistant",
                "text": f"对话内容 {i+1}",
            },
        )
        events.append(event)

    # 基于中间的事件创建记忆
    source_event = events[2]
    memory = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="fact",
        content="从对话中提取的事实",
        source_event_ids=[source_event.event_id],
        confidence=0.85,
        valid_from=datetime.utcnow(),
    )

    db_session.commit()
    return memory, events


@pytest.fixture
def conflict_chain_setup(db_session):
    """创建冲突链路场景"""
    memory_repo = StructuredMemoryRepository(db_session)
    tenant_id = "test_tenant_2"
    user_id = "test_user_2"
    base_time = datetime.utcnow()

    # 创建冲突链路：3 个互相替代的记忆
    m1 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="preference",
        content="版本 1: 用户喜欢红色",
        source_event_ids=[uuid4()],
        confidence=0.7,
        valid_from=base_time,
        valid_to=base_time + timedelta(days=1),
    )

    m2 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="preference",
        content="版本 2: 用户喜欢蓝色",
        source_event_ids=[uuid4()],
        confidence=0.8,
        valid_from=base_time + timedelta(days=1),
        valid_to=base_time + timedelta(days=2),
        supersedes_id=m1.id,
    )
    m1.superseded_by_id = m2.id

    m3 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="preference",
        content="版本 3: 用户喜欢绿色",
        source_event_ids=[uuid4()],
        confidence=0.9,
        valid_from=base_time + timedelta(days=2),
        supersedes_id=m2.id,
    )
    m2.superseded_by_id = m3.id

    db_session.commit()
    return [m1, m2, m3]


class TestCreateFeedbackAPI:
    """测试创建反馈 API"""

    def test_create_feedback_success(self, client, sample_memory_with_context):
        """测试成功创建反馈"""
        memory, _ = sample_memory_with_context

        response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "incorrect",
                "comment": "这个记忆内容不准确",
                "reporter": "user_123",
            },
        )

        assert response.status_code == 201
        data = response.json()

        assert data["memory_id"] == memory.id
        assert data["feedback_type"] == "incorrect"
        assert data["comment"] == "这个记忆内容不准确"
        assert data["reporter"] == "user_123"
        assert data["status"] == "pending"
        assert data["memory_content"] == memory.content
        assert data["tenant_id"] == memory.tenant_id
        assert data["user_id"] == memory.user_id
        assert data["memory_status"] == "valid"
        assert "created_at" in data

    def test_create_feedback_minimal(self, client, sample_memory_with_context):
        """测试最小参数创建反馈"""
        memory, _ = sample_memory_with_context

        response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "conflict",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["comment"] is None
        assert data["reporter"] is None

    def test_create_feedback_memory_not_found(self, client):
        """测试创建反馈时记忆不存在"""
        response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": 99999,
                "feedback_type": "incorrect",
            },
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_create_feedback_invalid_type(self, client, sample_memory_with_context):
        """测试无效的反馈类型"""
        memory, _ = sample_memory_with_context

        response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "invalid_type",
            },
        )

        assert response.status_code == 422  # Validation error


class TestListFeedbackAPI:
    """测试查询反馈列表 API"""

    @pytest.fixture
    def sample_feedbacks(self, client, sample_memory_with_context):
        """创建多个反馈"""
        memory, _ = sample_memory_with_context

        feedback_ids = []
        for i, fb_type in enumerate(["incorrect", "outdated", "conflict"]):
            response = client.post(
                "/api/v1/admin/feedback",
                json={
                    "memory_id": memory.id,
                    "feedback_type": fb_type,
                    "comment": f"反馈 {i+1}",
                    "reporter": f"user_{i+1}",
                },
            )
            feedback_ids.append(response.json()["id"])

        # 将第一个反馈标记为已解决
        client.put(
            f"/api/v1/admin/feedback/{feedback_ids[0]}",
            json={
                "status": "resolved",
                "resolution_note": "已处理",
                "resolved_by": "admin_1",
            },
        )

        return feedback_ids

    def test_list_all_feedbacks(self, client, sample_feedbacks):
        """测试查询所有反馈"""
        response = client.get("/api/v1/admin/feedback")

        assert response.status_code == 200
        data = response.json()

        assert isinstance(data, list)
        assert len(data) >= 3

    def test_list_feedbacks_with_status_filter(self, client, sample_feedbacks):
        """测试按状态过滤"""
        # 查询 pending 状态
        response = client.get("/api/v1/admin/feedback?status=pending")
        assert response.status_code == 200
        pending_data = response.json()
        assert len(pending_data) >= 2

        # 查询 resolved 状态
        response = client.get("/api/v1/admin/feedback?status=resolved")
        assert response.status_code == 200
        resolved_data = response.json()
        assert len(resolved_data) >= 1

    def test_list_feedbacks_with_type_filter(self, client, sample_feedbacks):
        """测试按反馈类型过滤"""
        response = client.get("/api/v1/admin/feedback?feedback_type=incorrect")

        assert response.status_code == 200
        data = response.json()
        assert all(f["feedback_type"] == "incorrect" for f in data)

    def test_list_feedbacks_with_memory_context_filters(
        self, client, sample_feedbacks, sample_memory_with_context
    ):
        """复核队列可按租户和用户筛选，并返回被反馈记忆的上下文。"""
        memory, _ = sample_memory_with_context
        response = client.get(
            "/api/v1/admin/feedback",
            params={"tenant_id": memory.tenant_id, "user_id": memory.user_id},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 3
        assert all(item["tenant_id"] == memory.tenant_id for item in data)
        assert all(item["user_id"] == memory.user_id for item in data)
        assert all(item["memory_content"] == memory.content for item in data)

    def test_list_feedbacks_with_pagination(self, client, sample_feedbacks):
        """测试分页"""
        response1 = client.get("/api/v1/admin/feedback?limit=2&offset=0")
        response2 = client.get("/api/v1/admin/feedback?limit=2&offset=2")

        assert response1.status_code == 200
        assert response2.status_code == 200

        data1 = response1.json()
        data2 = response2.json()

        assert len(data1) == 2
        # 验证不重复
        ids1 = {f["id"] for f in data1}
        ids2 = {f["id"] for f in data2}
        assert ids1.isdisjoint(ids2)


class TestGetFeedbackAPI:
    """测试查询单个反馈 API"""

    def test_get_feedback_success(self, client, sample_memory_with_context):
        """测试成功查询反馈"""
        memory, _ = sample_memory_with_context

        # 先创建反馈
        create_response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "incorrect",
                "comment": "测试反馈",
            },
        )
        feedback_id = create_response.json()["id"]

        # 查询反馈
        response = client.get(f"/api/v1/admin/feedback/{feedback_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == feedback_id
        assert data["comment"] == "测试反馈"

    def test_get_feedback_not_found(self, client):
        """测试查询不存在的反馈"""
        response = client.get("/api/v1/admin/feedback/99999")
        assert response.status_code == 404


class TestUpdateFeedbackAPI:
    """测试更新反馈 API"""

    @pytest.fixture
    def pending_feedback_id(self, client, sample_memory_with_context):
        """创建待处理的反馈"""
        memory, _ = sample_memory_with_context

        response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "incorrect",
                "comment": "需要复核",
            },
        )
        return response.json()["id"]

    def test_update_feedback_to_reviewed(self, client, pending_feedback_id):
        """测试标记为已复核"""
        response = client.put(
            f"/api/v1/admin/feedback/{pending_feedback_id}",
            json={
                "status": "reviewed",
                "resolution_note": "正在处理",
                "resolved_by": "admin_1",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "reviewed"
        assert data["resolution_note"] == "正在处理"
        assert data["resolved_by"] == "admin_1"

    def test_update_feedback_to_resolved(self, client, pending_feedback_id):
        """测试标记为已解决"""
        response = client.put(
            f"/api/v1/admin/feedback/{pending_feedback_id}",
            json={
                "status": "resolved",
                "resolution_note": "已修复",
                "resolved_by": "admin_2",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "resolved"
        assert data["resolved_at"] is not None

        reopen_response = client.put(
            f"/api/v1/admin/feedback/{pending_feedback_id}",
            json={
                "status": "reviewed",
                "resolution_note": "重新检查",
                "resolved_by": "admin_2",
            },
        )
        assert reopen_response.status_code == 200
        reopened = reopen_response.json()
        assert reopened["status"] == "reviewed"
        assert reopened["resolved_at"] is None

    def test_update_feedback_not_found(self, client):
        """测试更新不存在的反馈"""
        response = client.put(
            "/api/v1/admin/feedback/99999",
            json={"status": "resolved"},
        )
        assert response.status_code == 404


class TestGetMemorySourcesAPI:
    """测试查看记忆源事件 API"""

    def test_get_memory_sources_with_context(
        self, client, sample_memory_with_context
    ):
        """测试获取记忆的源事件和上下文"""
        memory, events = sample_memory_with_context

        response = client.get(
            f"/api/v1/admin/memories/{memory.id}/sources?context_window=2"
        )

        assert response.status_code == 200
        data = response.json()

        # 验证记忆信息
        assert data["memory_id"] == memory.id
        assert data["memory_content"] == "从对话中提取的事实"
        assert data["confidence"] == 0.85

        # 验证源事件
        assert len(data["source_events"]) == 1
        source_event = data["source_events"][0]
        assert source_event["event_type"] == "message"
        assert source_event["content"]["text"] == "对话内容 3"

        # 验证上下文（前 2 + 后 2 = 4 条）
        assert source_event["context"] is not None
        assert len(source_event["context"]) == 4

    def test_get_memory_sources_no_context(
        self, client, sample_memory_with_context
    ):
        """测试不获取上下文"""
        memory, _ = sample_memory_with_context

        response = client.get(
            f"/api/v1/admin/memories/{memory.id}/sources?context_window=0"
        )

        assert response.status_code == 200
        data = response.json()

        source_event = data["source_events"][0]
        # 上下文为空或不存在
        assert source_event["context"] is None or len(source_event["context"]) == 0

    def test_source_context_excludes_other_session(
        self, client, db_session, sample_memory_with_context,
    ):
        memory, _events = sample_memory_with_context
        RawEventRepository(db_session).create(
            event_id=uuid4(), tenant_id="test_tenant", user_id="test_user",
            session_id="other-session", event_type="message",
            content={"role": "user", "text": "其他会话的消息"},
        )
        db_session.commit()

        response = client.get(
            f"/api/v1/admin/memories/{memory.id}/sources?context_window=10"
        )

        assert response.status_code == 200
        context = response.json()["source_events"][0]["context"]
        assert len(context) == 4
        assert all(item["content"]["text"] != "其他会话的消息" for item in context)

    def test_get_memory_sources_not_found(self, client):
        """测试查询不存在的记忆"""
        response = client.get("/api/v1/admin/memories/99999/sources")
        assert response.status_code == 404


class TestGetMemoryTraceAPI:
    """测试查看冲突链路 API"""

    def test_get_memory_trace_both_directions(self, client, conflict_chain_setup):
        """测试获取完整冲突链路"""
        memories = conflict_chain_setup
        middle_memory = memories[1]  # 中间的记忆

        response = client.get(
            f"/api/v1/admin/memories/{middle_memory.id}/trace?direction=both"
        )

        assert response.status_code == 200
        data = response.json()

        assert data["memory_id"] == middle_memory.id
        assert data["total_nodes"] == 3

        # 验证链路顺序
        chain = data["chain"]
        assert chain[0]["content"] == "版本 1: 用户喜欢红色"
        assert chain[1]["content"] == "版本 2: 用户喜欢蓝色"
        assert chain[2]["content"] == "版本 3: 用户喜欢绿色"

        # 验证冲突关系
        assert chain[0]["superseded_by_id"] == memories[1].id
        assert chain[1]["supersedes_id"] == memories[0].id
        assert chain[1]["superseded_by_id"] == memories[2].id
        assert chain[2]["supersedes_id"] == memories[1].id

    def test_get_memory_trace_backward_only(self, client, conflict_chain_setup):
        """测试只向后追溯"""
        memories = conflict_chain_setup
        last_memory = memories[2]

        response = client.get(
            f"/api/v1/admin/memories/{last_memory.id}/trace?direction=backward"
        )

        assert response.status_code == 200
        data = response.json()

        # 应该返回所有 3 个节点（包括当前记忆）
        assert data["total_nodes"] == 3
        assert data["chain"][-1]["content"] == "版本 3: 用户喜欢绿色"

    def test_get_memory_trace_forward_only(self, client, conflict_chain_setup):
        """测试只向前追溯"""
        memories = conflict_chain_setup
        first_memory = memories[0]

        response = client.get(
            f"/api/v1/admin/memories/{first_memory.id}/trace?direction=forward"
        )

        assert response.status_code == 200
        data = response.json()

        # 应该返回所有 3 个节点（包括当前记忆）
        assert data["total_nodes"] == 3
        assert data["chain"][0]["content"] == "版本 1: 用户喜欢红色"

    def test_get_memory_trace_no_conflicts(
        self, client, sample_memory_with_context
    ):
        """测试没有冲突的记忆"""
        memory, _ = sample_memory_with_context

        response = client.get(f"/api/v1/admin/memories/{memory.id}/trace")

        assert response.status_code == 200
        data = response.json()

        # 只返回当前记忆本身
        assert data["total_nodes"] == 1
        assert data["chain"][0]["content"] == "从对话中提取的事实"

    def test_get_memory_trace_not_found(self, client):
        """测试查询不存在的记忆"""
        response = client.get("/api/v1/admin/memories/99999/trace")
        assert response.status_code == 404


class TestCompleteReviewWorkflow:
    """测试完整的复核工作流"""

    def test_complete_review_workflow(self, client, sample_memory_with_context):
        """测试从反馈创建到处理的完整流程"""
        memory, _ = sample_memory_with_context

        # 1. 用户创建反馈
        create_response = client.post(
            "/api/v1/admin/feedback",
            json={
                "memory_id": memory.id,
                "feedback_type": "incorrect",
                "comment": "这条记忆有问题",
                "reporter": "user_456",
            },
        )
        assert create_response.status_code == 201
        feedback_id = create_response.json()["id"]

        # 2. 管理员查看待处理的反馈
        list_response = client.get("/api/v1/admin/feedback?status=pending")
        assert list_response.status_code == 200
        pending_feedbacks = list_response.json()
        assert any(f["id"] == feedback_id for f in pending_feedbacks)

        # 3. 管理员查看记忆的源事件
        sources_response = client.get(
            f"/api/v1/admin/memories/{memory.id}/sources?context_window=2"
        )
        assert sources_response.status_code == 200
        sources_data = sources_response.json()
        assert len(sources_data["source_events"]) > 0

        # 4. 管理员查看冲突链路
        trace_response = client.get(
            f"/api/v1/admin/memories/{memory.id}/trace"
        )
        assert trace_response.status_code == 200

        # 5. 管理员标记为已复核
        review_response = client.put(
            f"/api/v1/admin/feedback/{feedback_id}",
            json={
                "status": "reviewed",
                "resolution_note": "已核实，确实有问题",
                "resolved_by": "admin_789",
            },
        )
        assert review_response.status_code == 200
        assert review_response.json()["status"] == "reviewed"

        # 6. 管理员最终标记为已解决
        resolve_response = client.put(
            f"/api/v1/admin/feedback/{feedback_id}",
            json={
                "status": "resolved",
                "resolution_note": "已更新记忆",
                "resolved_by": "admin_789",
            },
        )
        assert resolve_response.status_code == 200
        resolved_data = resolve_response.json()
        assert resolved_data["status"] == "resolved"
        assert resolved_data["resolved_at"] is not None

        # 7. 验证反馈已不在待处理列表中
        final_list_response = client.get("/api/v1/admin/feedback?status=pending")
        final_pending = final_list_response.json()
        assert not any(f["id"] == feedback_id for f in final_pending)
