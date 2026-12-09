"""API 集成测试

测试所有 API 端点的功能:
- 写入接口
- 召回接口
- 健康检查接口
"""

from uuid import uuid4


# ============================================================================
# 根路由测试
# ============================================================================


def test_root(client):
    """测试根路由"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Mnemos"
    assert data["status"] == "running"
    assert "version" in data
    assert "docs" in data


# ============================================================================
# 健康检查测试
# ============================================================================


def test_health_check(client):
    """测试健康检查"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "timestamp" in data
    assert "services" in data


# ============================================================================
# 写入接口测试
# ============================================================================


def test_write_event_success(client):
    """测试成功写入事件"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "event_type": "message",
        "content": {
            "role": "user",
            "text": "我喜欢吃苹果",
        },
    }

    response = client.post("/api/v1/write", json=payload)
    assert response.status_code == 201
    data = response.json()

    assert "event_id" in data
    assert data["agent_id"] == "default"
    assert data["status"] == "accepted"
    assert "extraction_queued" in data
    assert "created_at" in data


def test_write_event_preserves_agent_id(client):
    response = client.post(
        "/api/v1/write",
        json={
            "tenant_id": "test_tenant",
            "user_id": "test_user",
            "agent_id": "roleplay-agent",
            "event_type": "message",
            "content": {"role": "user", "text": "我穿越到了天成大陆"},
        },
    )

    assert response.status_code == 201
    assert response.json()["agent_id"] == "roleplay-agent"


def test_write_event_with_event_id(client):
    """测试带 event_id 的写入 (幂等性)"""
    event_id = str(uuid4())
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "event_id": event_id,
        "event_type": "message",
        "content": {
            "role": "user",
            "text": "测试幂等性",
        },
    }

    # 第一次写入
    response1 = client.post("/api/v1/write", json=payload)
    assert response1.status_code == 201
    data1 = response1.json()
    assert data1["event_id"] == event_id

    # 第二次写入 (相同 event_id)
    response2 = client.post("/api/v1/write", json=payload)
    assert response2.status_code == 201
    data2 = response2.json()
    assert data2["event_id"] == event_id


def test_write_event_invalid_event_type(client):
    """测试无效的事件类型"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "event_type": "invalid_type",  # 无效类型
        "content": {
            "role": "user",
            "text": "测试",
        },
    }

    response = client.post("/api/v1/write", json=payload)
    assert response.status_code == 422  # Pydantic 验证错误


def test_write_event_missing_required_fields(client):
    """测试缺少必填字段"""
    payload = {
        "tenant_id": "test_tenant",
        # 缺少 user_id
        "event_type": "message",
        "content": {
            "text": "测试",
        },
    }

    response = client.post("/api/v1/write", json=payload)
    assert response.status_code == 422


def test_write_event_empty_content(client):
    """测试空内容"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "event_type": "message",
        "content": {},  # 空内容
    }

    response = client.post("/api/v1/write", json=payload)
    assert response.status_code == 422


# ============================================================================
# 召回接口测试
# ============================================================================


def test_recall_memories_empty(client):
    """测试召回空结果"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "用户喜欢什么?",
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "memories" in data
    assert "total" in data
    assert "retrieval_strategy" in data
    assert data["total"] == 0
    assert len(data["memories"]) == 0


def test_recall_memories_with_limit(client):
    """测试带 limit 参数的召回"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "测试查询",
        "limit": 5,
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["memories"]) <= 5


def test_recall_memories_with_min_confidence(client):
    """测试带最低置信度过滤的召回"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "测试查询",
        "min_confidence": 0.8,
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 200
    data = response.json()

    # 验证所有返回的记忆置信度都 >= 0.8
    for memory in data["memories"]:
        assert memory["confidence"] >= 0.8


def test_recall_memories_with_time_range(client):
    """测试带时间范围的召回"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "测试查询",
        "time_range": {
            "start": "2024-01-01T00:00:00Z",
            "end": "2024-12-31T23:59:59Z",
        },
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 200


def test_recall_memories_invalid_time_range(client):
    """测试无效的时间范围 (end < start)"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "测试查询",
        "time_range": {
            "start": "2024-12-31T23:59:59Z",
            "end": "2024-01-01T00:00:00Z",  # end < start
        },
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 422


def test_recall_memories_missing_query(client):
    """测试缺少 query 字段"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        # 缺少 query
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 422


def test_recall_memories_invalid_limit(client):
    """测试无效的 limit 值"""
    payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "测试查询",
        "limit": 0,  # limit 必须 >= 1
    }

    response = client.post("/api/v1/recall", json=payload)
    assert response.status_code == 422


# ============================================================================
# 端到端测试
# ============================================================================


def test_write_and_recall_flow(client):
    """测试写入和召回的完整流程"""
    # 1. 写入事件
    write_payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "event_type": "message",
        "content": {
            "role": "user",
            "text": "我喜欢吃苹果和香蕉",
        },
    }

    write_response = client.post("/api/v1/write", json=write_payload)
    assert write_response.status_code == 201

    # 2. 召回记忆 (注意: 实际环境中需要等待抽取完成)
    recall_payload = {
        "tenant_id": "test_tenant",
        "user_id": "test_user",
        "query": "用户喜欢吃什么水果?",
    }

    recall_response = client.post("/api/v1/recall", json=recall_payload)
    assert recall_response.status_code == 200

    # 注意: 由于是测试环境,抽取流程可能未完成,所以可能返回空结果
    # 这里主要测试 API 调用是否成功
    data = recall_response.json()
    assert "memories" in data
    assert "total" in data
