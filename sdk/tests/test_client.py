"""SDK 单元测试"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import httpx

from mnemos_sdk import MnemosClient
from mnemos_sdk.exceptions import (
    MnemosConnectionError,
    MnemosAPIError,
    MnemosValidationError,
    MnemosTimeoutError,
)


@pytest.fixture
def client():
    """创建测试客户端"""
    return MnemosClient(base_url="http://test.local:8000")


@pytest.fixture
def mock_response():
    """模拟 HTTP 响应"""
    def _mock_response(status_code=200, json_data=None):
        response = Mock(spec=httpx.Response)
        response.status_code = status_code
        response.json.return_value = json_data or {}
        response.raise_for_status = Mock()
        if status_code >= 400:
            response.raise_for_status.side_effect = httpx.HTTPStatusError(
                message=f"HTTP {status_code}",
                request=Mock(),
                response=response,
            )
        return response
    return _mock_response


class TestMnemosClient:
    """测试 MnemosClient 基础功能"""

    def test_client_initialization(self):
        """测试客户端初始化"""
        client = MnemosClient(
            base_url="http://localhost:8000",
            api_key="test-key",
            timeout=60.0,
            max_retries=5,
        )
        assert client.base_url == "http://localhost:8000"
        assert client.api_key == "test-key"
        assert client.timeout == 60.0
        assert client.max_retries == 5

    def test_client_strips_trailing_slash(self):
        """测试客户端自动去除 base_url 末尾斜杠"""
        client = MnemosClient(base_url="http://localhost:8000/")
        assert client.base_url == "http://localhost:8000"

    def test_context_manager_sync(self, client):
        """测试同步上下文管理器"""
        with client as c:
            assert c is client
        # 确保连接已关闭
        assert client._client.is_closed

    @pytest.mark.asyncio
    async def test_context_manager_async(self, client):
        """测试异步上下文管理器"""
        async with client as c:
            assert c is client
        # 异步客户端应该被关闭（如果有创建）
        if client._async_client:
            assert client._async_client.is_closed


class TestWriteMethod:
    """测试 write() 方法"""

    def test_write_success(self, client, mock_response):
        """测试写入成功"""
        expected_response = {
            "event_id": "test-event-123",
            "status": "accepted",
            "extraction_queued": True,
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ):
            response = client.write(
                tenant_id="test-tenant",
                user_id="test-user",
                content={"text": "我喜欢苹果"},
            )

            assert response.event_id == "test-event-123"
            assert response.status == "accepted"
            assert response.extraction_queued is True

    def test_write_with_all_params(self, client, mock_response):
        """测试写入时使用所有参数"""
        expected_response = {
            "event_id": "test-event-456",
            "status": "accepted",
            "extraction_queued": True,
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ) as mock_request:
            response = client.write(
                tenant_id="test-tenant",
                user_id="test-user",
                content={"role": "user", "text": "测试内容"},
                event_id="custom-event-id",
                session_id="session-123",
                event_type="message",
                metadata={"key": "value"},
            )

            assert response.event_id == "test-event-456"
            # 验证请求参数
            call_args = mock_request.call_args
            assert call_args[0][0] == "POST"
            assert call_args[0][1] == "/api/v1/write"

    def test_write_validation_error(self, client):
        """测试写入时验证失败"""
        with pytest.raises(Exception):  # Pydantic 会抛出验证错误
            client.write(
                tenant_id="",  # 空字符串应该失败
                user_id="test-user",
                content={"text": "测试"},
            )

    def test_write_api_error(self, client, mock_response):
        """测试 API 返回错误"""
        error_response = mock_response(
            500, {"detail": "Internal server error"}
        )

        with patch.object(client._client, "request", return_value=error_response):
            with pytest.raises(MnemosAPIError) as exc_info:
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )
            assert exc_info.value.status_code == 500

    def test_write_validation_error_422(self, client, mock_response):
        """测试 422 验证错误"""
        error_response = mock_response(
            422, {"detail": "Validation failed"}
        )

        with patch.object(client._client, "request", return_value=error_response):
            with pytest.raises(MnemosValidationError):
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )

    def test_write_connection_error(self, client):
        """测试连接失败"""
        with patch.object(
            client._client,
            "request",
            side_effect=httpx.NetworkError("Connection failed"),
        ):
            with pytest.raises(MnemosConnectionError) as exc_info:
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )
            assert "Failed to connect" in str(exc_info.value)

    def test_write_timeout_error(self, client):
        """测试请求超时"""
        with patch.object(
            client._client,
            "request",
            side_effect=httpx.TimeoutException("Request timeout"),
        ):
            with pytest.raises(MnemosTimeoutError):
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )


class TestRecallMethod:
    """测试 recall() 方法"""

    def test_recall_success(self, client, mock_response):
        """测试召回成功"""
        expected_response = {
            "memories": [
                {
                    "memory_id": "mem-123",
                    "content": "用户喜欢吃苹果",
                    "memory_type": "preference",
                    "confidence": 0.85,
                    "source_ref": {
                        "event_ids": ["event-123"],
                        "created_at": "2026-07-07T10:00:00Z",
                    },
                    "valid_period": {
                        "from": "2026-07-07T10:00:00Z",
                        "to": None,
                    },
                }
            ],
            "total": 1,
            "retrieval_strategy": "semantic+keyword",
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ):
            response = client.recall(
                tenant_id="test-tenant",
                user_id="test-user",
                query="用户喜欢什么？",
            )

            assert response.total == 1
            assert len(response.memories) == 1
            assert response.memories[0].memory_id == "mem-123"
            assert response.memories[0].content == "用户喜欢吃苹果"
            assert response.memories[0].confidence == 0.85

    def test_recall_with_filters(self, client, mock_response):
        """测试带过滤条件的召回"""
        expected_response = {
            "memories": [],
            "total": 0,
            "retrieval_strategy": "semantic",
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ) as mock_request:
            response = client.recall(
                tenant_id="test-tenant",
                user_id="test-user",
                query="测试查询",
                intent="task",
                limit=20,
                min_confidence=0.8,
                time_range={"start": "2026-07-01T00:00:00Z", "end": "2026-07-07T23:59:59Z"},
            )

            assert response.total == 0
            # 验证请求参数
            call_args = mock_request.call_args
            assert call_args[0][1] == "/api/v1/recall"

    def test_recall_empty_result(self, client, mock_response):
        """测试召回空结果"""
        expected_response = {
            "memories": [],
            "total": 0,
            "retrieval_strategy": "semantic",
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ):
            response = client.recall(
                tenant_id="test-tenant",
                user_id="test-user",
                query="不存在的内容",
            )

            assert response.total == 0
            assert len(response.memories) == 0


class TestHealthMethod:
    """测试 health() 方法"""

    def test_health_success(self, client, mock_response):
        """测试健康检查成功"""
        expected_response = {
            "status": "healthy",
            "database": "connected",
            "redis": "connected",
        }

        with patch.object(
            client._client, "request", return_value=mock_response(200, expected_response)
        ):
            response = client.health()
            assert response["status"] == "healthy"

    def test_health_failure(self, client, mock_response):
        """测试健康检查失败"""
        with patch.object(
            client._client, "request", return_value=mock_response(503, {"status": "unhealthy"})
        ):
            with pytest.raises(MnemosAPIError):
                client.health()


class TestAsyncMethods:
    """测试异步方法"""

    @pytest.mark.asyncio
    async def test_awrite_success(self, client, mock_response):
        """测试异步写入成功"""
        expected_response = {
            "event_id": "test-event-async",
            "status": "accepted",
            "extraction_queued": True,
        }

        # 创建异步 mock
        from unittest.mock import AsyncMock

        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.request = AsyncMock(
            return_value=mock_response(200, expected_response)
        )
        client._async_client = mock_async_client

        response = await client.awrite(
            tenant_id="test-tenant",
            user_id="test-user",
            content={"text": "异步测试"},
        )

        assert response.event_id == "test-event-async"

    @pytest.mark.asyncio
    async def test_arecall_success(self, client, mock_response):
        """测试异步召回成功"""
        expected_response = {
            "memories": [],
            "total": 0,
            "retrieval_strategy": "semantic",
        }

        from unittest.mock import AsyncMock

        mock_async_client = MagicMock(spec=httpx.AsyncClient)
        mock_async_client.request = AsyncMock(
            return_value=mock_response(200, expected_response)
        )
        client._async_client = mock_async_client

        response = await client.arecall(
            tenant_id="test-tenant",
            user_id="test-user",
            query="异步查询",
        )

        assert response.total == 0


class TestRetryMechanism:
    """测试重试机制"""

    @pytest.mark.skip(reason="Tenacity retry mechanism is tested through integration tests")
    def test_retry_on_network_error(self, client, mock_response):
        """测试网络错误时自动重试"""
        # 由于 tenacity 的 retry 装饰器已经应用，我们只测试最终成功的情况
        call_count = {"count": 0}

        def side_effect(*args, **kwargs):
            call_count["count"] += 1
            if call_count["count"] == 1:
                # 第一次失败
                raise httpx.NetworkError("Connection failed")
            # 第二次成功
            return mock_response(200, {"event_id": "success", "status": "accepted", "extraction_queued": True})

        with patch.object(client._client, "request", side_effect=side_effect):
            response = client.write(
                tenant_id="test-tenant",
                user_id="test-user",
                content={"text": "重试测试"},
            )
            assert response.event_id == "success"
            # 验证至少重试了一次
            assert call_count["count"] >= 2

    def test_retry_exhausted(self, client):
        """测试重试次数用尽"""
        # 模拟持续失败的情况
        with patch.object(
            client._client,
            "request",
            side_effect=httpx.NetworkError("Persistent failure"),
        ):
            with pytest.raises(MnemosConnectionError):
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )

    def test_no_retry_on_client_error(self, client, mock_response):
        """测试客户端错误（4xx）不进行重试"""
        call_count = {"count": 0}

        def side_effect(*args, **kwargs):
            call_count["count"] += 1
            return mock_response(400, {"detail": "Bad request"})

        with patch.object(client._client, "request", side_effect=side_effect):
            with pytest.raises(MnemosAPIError):
                client.write(
                    tenant_id="test-tenant",
                    user_id="test-user",
                    content={"text": "测试"},
                )
            # 客户端错误不应该重试
            assert call_count["count"] == 1
