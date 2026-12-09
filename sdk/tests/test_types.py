"""测试数据类型的验证"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from mnemos_sdk.types import (
    WriteRequest,
    RecallRequest,
    TimeRange,
    Memory,
    SourceRef,
    ValidPeriod,
)


class TestWriteRequest:
    """测试 WriteRequest 验证"""

    def test_valid_request(self):
        """测试有效请求"""
        request = WriteRequest(
            tenant_id="test",
            user_id="user1",
            content={"text": "hello"}
        )
        assert request.tenant_id == "test"
        assert request.user_id == "user1"
        assert request.content == {"text": "hello"}

    def test_empty_tenant_id(self):
        """测试空租户ID"""
        with pytest.raises(ValidationError):
            WriteRequest(
                tenant_id="",
                user_id="user1",
                content={"text": "hello"}
            )

    def test_empty_content(self):
        """测试空内容"""
        with pytest.raises(ValidationError):
            WriteRequest(
                tenant_id="test",
                user_id="user1",
                content={}
            )

    def test_optional_fields(self):
        """测试可选字段"""
        request = WriteRequest(
            tenant_id="test",
            user_id="user1",
            content={"text": "hello"},
            event_id="evt-123",
            session_id="sess-456",
            event_type="action",
            metadata={"key": "value"}
        )
        assert request.event_id == "evt-123"
        assert request.session_id == "sess-456"
        assert request.metadata == {"key": "value"}


class TestRecallRequest:
    """测试 RecallRequest 验证"""

    def test_valid_request(self):
        """测试有效请求"""
        request = RecallRequest(
            tenant_id="test",
            user_id="user1",
            query="test query"
        )
        assert request.tenant_id == "test"
        assert request.query == "test query"
        assert request.limit == 10  # 默认值

    def test_empty_query(self):
        """测试空查询"""
        with pytest.raises(ValidationError):
            RecallRequest(
                tenant_id="test",
                user_id="user1",
                query=""
            )

    def test_limit_range(self):
        """测试 limit 范围"""
        # 有效范围
        request = RecallRequest(
            tenant_id="test",
            user_id="user1",
            query="test",
            limit=50
        )
        assert request.limit == 50

        # 超出范围
        with pytest.raises(ValidationError):
            RecallRequest(
                tenant_id="test",
                user_id="user1",
                query="test",
                limit=0
            )

        with pytest.raises(ValidationError):
            RecallRequest(
                tenant_id="test",
                user_id="user1",
                query="test",
                limit=101
            )

    def test_confidence_range(self):
        """测试置信度范围"""
        request = RecallRequest(
            tenant_id="test",
            user_id="user1",
            query="test",
            min_confidence=0.7
        )
        assert request.min_confidence == 0.7

        # 超出范围
        with pytest.raises(ValidationError):
            RecallRequest(
                tenant_id="test",
                user_id="user1",
                query="test",
                min_confidence=1.5
            )


class TestTimeRange:
    """测试 TimeRange"""

    def test_valid_range(self):
        """测试有效时间范围"""
        now = datetime.now()
        time_range = TimeRange(start=now, end=now)
        assert time_range.start == now
        assert time_range.end == now

    def test_optional_fields(self):
        """测试可选字段"""
        time_range = TimeRange()
        assert time_range.start is None
        assert time_range.end is None


class TestMemory:
    """测试 Memory 数据类型"""

    def test_valid_memory(self):
        """测试有效记忆对象"""
        memory = Memory(
            memory_id="mem-123",
            content="Test memory",
            memory_type="fact",
            confidence=0.85,
            source_ref=SourceRef(
                event_ids=["evt-1"],
                created_at=datetime.now()
            ),
            valid_period=ValidPeriod(
                **{"from": datetime.now(), "to": None}
            )
        )
        assert memory.memory_id == "mem-123"
        assert memory.confidence == 0.85

    def test_confidence_range(self):
        """测试置信度范围验证"""
        with pytest.raises(ValidationError):
            Memory(
                memory_id="mem-123",
                content="Test",
                memory_type="fact",
                confidence=1.5,  # 超出范围
                source_ref=SourceRef(
                    event_ids=["evt-1"],
                    created_at=datetime.now()
                ),
                valid_period=ValidPeriod(
                    **{"from": datetime.now(), "to": None}
                )
            )

    def test_memory_type_validation(self):
        """测试记忆类型验证"""
        with pytest.raises(ValidationError):
            Memory(
                memory_id="mem-123",
                content="Test",
                memory_type="invalid_type",  # 无效类型
                confidence=0.8,
                source_ref=SourceRef(
                    event_ids=["evt-1"],
                    created_at=datetime.now()
                ),
                valid_period=ValidPeriod(
                    **{"from": datetime.now(), "to": None}
                )
            )
