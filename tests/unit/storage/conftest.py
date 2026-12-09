"""测试用数据库 fixtures"""

from uuid import uuid4

import pytest


@pytest.fixture
def sample_event_data():
    """示例原始事件数据"""
    return {
        "event_id": uuid4(),
        "tenant_id": "test-tenant",
        "user_id": "test-user-1",
        "event_type": "message",
        "content": {
            "role": "user",
            "text": "我喜欢喝拿铁咖啡",
        },
        "metadata": {"source": "chat"},
    }


@pytest.fixture
def sample_memory_data():
    """示例结构化记忆数据"""
    return {
        "memory_id": uuid4(),
        "tenant_id": "test-tenant",
        "user_id": "test-user-1",
        "memory_type": "preference",
        "content": "用户喜欢喝拿铁咖啡",
        "source_event_ids": [uuid4()],
        "confidence": 0.9,
    }


@pytest.fixture
def sample_vector_data():
    """示例向量数据"""
    # 生成一个 3072 维的随机向量 (模拟 text-embedding-3-large)
    import random
    return [random.random() for _ in range(3072)]


@pytest.fixture
def sample_queue_data():
    """示例队列任务数据"""
    return {
        "event_id": uuid4(),
        "tenant_id": "test-tenant",
        "user_id": "test-user-1",
        "priority": 0,
    }
