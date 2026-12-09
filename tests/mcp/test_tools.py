"""
测试 MCP Server 工具实现

使用 Mock 隔离 HTTP 层，验证:
- API 路径正确
- 请求体字段与 API Pydantic 模型对齐
- 响应字段解析正确
- 错误处理友好
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# 设置测试环境变量 (必须在导入 server 之前)
os.environ["MNEMOS_API_URL"] = "http://test-api:8000"
os.environ["MNEMOS_TENANT_ID"] = "test_tenant"
os.environ["MNEMOS_USER_ID"] = "test_user"
os.environ["MNEMOS_AGENT_ID"] = "test-agent"
os.environ["MNEMOS_MAX_RETRIES"] = "0"  # 测试时不重试，加快速度

from mnemos.mcp.server import (  # noqa: E402
    mnemos_get_evidence,
    mnemos_health,
    mnemos_recall,
    mnemos_report_feedback,
    mnemos_write,
)


def _mock_client(*, get_json=None, post_json=None, side_effect=None):
    """构造一个 mock 的 httpx.AsyncClient 上下文管理器。

    返回可用于 patch("httpx.AsyncClient") 的 MagicMock。
    """
    mock_client_instance = MagicMock()

    def _make_response(json_data):
        resp = MagicMock()
        resp.json = MagicMock(return_value=json_data)
        resp.raise_for_status = MagicMock()
        return resp

    if side_effect is not None:
        mock_client_instance.get = AsyncMock(side_effect=side_effect)
        mock_client_instance.post = AsyncMock(side_effect=side_effect)
    else:
        if get_json is not None:
            mock_client_instance.get = AsyncMock(return_value=_make_response(get_json))
        if post_json is not None:
            mock_client_instance.post = AsyncMock(return_value=_make_response(post_json))

    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_client_instance)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_async_client = MagicMock(return_value=mock_ctx)
    return mock_async_client, mock_client_instance


# ===== write =====


@pytest.mark.asyncio
async def test_mnemos_write_success():
    """写入成功，且请求路径/body 正确"""
    mock_client, instance = _mock_client(
        post_json={
            "event_id": "abc-123",
            "status": "accepted",
            "agent_id": "test-agent",
            "extraction_queued": True,
        }
    )

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_write(content="我喜欢喝咖啡")

    assert result["success"] is True
    assert result["event_id"] == "abc-123"
    assert result["extraction_queued"] is True

    # 验证路径与请求体
    call = instance.post.call_args
    assert call.args[0] == "http://test-api:8000/api/v1/write"
    body = call.kwargs["json"]
    assert body["tenant_id"] == "test_tenant"
    assert body["user_id"] == "test_user"
    assert body["agent_id"] == "test-agent"
    assert body["event_type"] == "message"
    # content 必须是 dict (对齐 API 的 Dict[str, Any])
    assert isinstance(body["content"], dict)
    assert body["content"]["text"] == "我喜欢喝咖啡"


@pytest.mark.asyncio
async def test_mnemos_write_connection_error():
    """连接失败返回友好错误"""
    mock_client, _ = _mock_client(side_effect=httpx.ConnectError("refused"))

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_write(content="x")

    assert result["success"] is False
    assert "无法连接" in result["message"]


# ===== recall =====


@pytest.mark.asyncio
async def test_mnemos_recall_success():
    """召回成功，正确解析 memories/total 字段"""
    mock_client, instance = _mock_client(
        post_json={
            "memories": [{"memory_id": "m1", "content": "咖啡"}],
            "total": 1,
            "detected_intent": "task",
            "retrieval_strategy": "semantic+keyword",
        }
    )

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_recall(
            query="喜欢喝什么",
            limit=5,
            min_confidence=0.7,
        )

    assert result["success"] is True
    assert result["count"] == 1
    assert len(result["memories"]) == 1
    assert result["detected_intent"] == "task"

    # 验证路径与参数
    call = instance.post.call_args
    assert call.args[0] == "http://test-api:8000/api/v1/recall"
    body = call.kwargs["json"]
    assert body["tenant_id"] == "test_tenant"
    assert body["user_id"] == "test_user"
    assert body["agent_id"] == "test-agent"
    assert body["limit"] == 5
    assert body["min_confidence"] == 0.7


@pytest.mark.asyncio
async def test_mnemos_recall_empty():
    """空召回结果"""
    mock_client, _ = _mock_client(post_json={"memories": [], "total": 0})

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_recall(query="不存在")

    assert result["success"] is True
    assert result["count"] == 0


# ===== get_evidence =====


@pytest.mark.asyncio
async def test_mnemos_get_evidence_success():
    """获取证据链，正确路径 /sources 与响应字段"""
    mock_client, instance = _mock_client(
        get_json={
            "memory_id": 123,
            "memory_content": "用户喜欢咖啡",
            "memory_type": "preference",
            "confidence": 0.9,
            "source_events": [{"event_id": "e1", "event_type": "message"}],
        }
    )

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_get_evidence(memory_id=123)

    assert result["success"] is True
    assert result["memory_content"] == "用户喜欢咖啡"
    assert len(result["source_events"]) == 1

    call = instance.get.call_args
    assert call.args[0] == "http://test-api:8000/api/v1/evidence/123"


# ===== report_feedback =====


@pytest.mark.asyncio
async def test_mnemos_report_feedback_success():
    """提交反馈，走租户凭证接口，body 含 memory_id。"""
    mock_client, instance = _mock_client(post_json={"id": 456, "status": "pending"})

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_report_feedback(
            memory_id=123, feedback_type="incorrect", comment="错了"
        )

    assert result["success"] is True
    assert result["feedback_id"] == 456

    call = instance.post.call_args
    assert call.args[0] == "http://test-api:8000/api/v1/feedback"
    body = call.kwargs["json"]
    assert body["memory_id"] == 123
    assert body["feedback_type"] == "incorrect"


@pytest.mark.asyncio
async def test_mnemos_report_feedback_invalid_type():
    """无效反馈类型直接返回错误，不发请求"""
    result = await mnemos_report_feedback(
        memory_id=123, feedback_type="wrong_recall", comment=""
    )

    assert result["success"] is False
    assert result["error"] == "InvalidFeedbackType"
    assert "incorrect" in result["message"]


# ===== health =====


@pytest.mark.asyncio
async def test_mnemos_health_success():
    """健康检查成功，路径 /health"""
    mock_client, instance = _mock_client(
        get_json={"status": "healthy", "version": "0.1.0", "services": {}}
    )

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_health()

    assert result["success"] is True
    assert result["status"] == "healthy"
    assert result["api_url"] == "http://test-api:8000"

    call = instance.get.call_args
    assert call.args[0] == "http://test-api:8000/health"


@pytest.mark.asyncio
async def test_mnemos_health_unreachable():
    """健康检查失败时优雅降级"""
    mock_client, _ = _mock_client(side_effect=httpx.ConnectError("refused"))

    with patch("httpx.AsyncClient", mock_client):
        result = await mnemos_health()

    assert result["success"] is False
    assert result["status"] == "unreachable"
    assert "无法连接" in result["message"]
