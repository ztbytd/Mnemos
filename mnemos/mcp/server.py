"""
Mnemos MCP Server

提供标准 MCP 协议接口，使 Claude Desktop 等客户端可以直接调用 Mnemos 记忆系统。

设计要点:
- 使用 FastMCP 框架，通过 stdio 传输与客户端通信
- 5 个工具: write / recall / get_evidence / report_feedback / health
- 友好的错误提示 + 连接重试 + 优雅降级
- API 路径与请求/响应格式严格对齐 mnemos.api 实际实现
"""

import logging
import os
import sys
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# 日志配置
# 重要: MCP 使用 stdout 进行 JSON-RPC 通信，任何日志/调试输出必须走 stderr，
# 否则会污染协议流导致客户端解析失败。
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("mnemos.mcp")

# ---------------------------------------------------------------------------
# 配置 (从环境变量读取)
# ---------------------------------------------------------------------------
MNEMOS_API_URL = os.getenv("MNEMOS_API_URL", "http://localhost:8000").rstrip("/")
MNEMOS_TENANT_ID = os.getenv("MNEMOS_TENANT_ID", "default")
MNEMOS_USER_ID = os.getenv("MNEMOS_USER_ID", "default")
MNEMOS_AGENT_ID = os.getenv("MNEMOS_AGENT_ID", "default")
MNEMOS_API_KEY = os.getenv("MNEMOS_API_KEY", "")

# 请求超时 & 重试配置
REQUEST_TIMEOUT = float(os.getenv("MNEMOS_TIMEOUT", "30.0"))
MAX_RETRIES = int(os.getenv("MNEMOS_MAX_RETRIES", "2"))

# 初始化 FastMCP 服务器
mcp = FastMCP("mnemos")


# ---------------------------------------------------------------------------
# HTTP 辅助函数: 统一封装请求、重试、错误处理
# ---------------------------------------------------------------------------
def _friendly_error(exc: Exception) -> str:
    """将异常转换为对用户友好、可操作的错误提示。"""
    if isinstance(exc, httpx.ConnectError):
        return (
            f"无法连接到 Mnemos API ({MNEMOS_API_URL})。请检查:\n"
            f"  1. Mnemos API 服务是否已启动\n"
            f"  2. MNEMOS_API_URL 环境变量是否正确\n"
            f"  3. 网络/防火墙是否放行该端口"
        )
    if isinstance(exc, httpx.TimeoutException):
        return (
            f"请求 Mnemos API 超时 (>{REQUEST_TIMEOUT}s)。"
            f"服务可能负载过高，请稍后重试。"
        )
    if isinstance(exc, httpx.HTTPStatusError):
        # 尝试解析后端返回的错误详情
        detail: Any = ""
        try:
            body = exc.response.json()
            detail = body.get("detail", body)
        except Exception:
            detail = exc.response.text
        return f"Mnemos API 返回错误 (HTTP {exc.response.status_code}): {detail}"
    return f"未知错误: {exc}"


async def _request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """发送 HTTP 请求，带连接重试机制。

    Args:
        method: HTTP 方法 (GET/POST)
        path: API 路径 (以 / 开头)
        json_body: 请求体 (POST 时使用)

    Returns:
        解析后的 JSON 响应

    Raises:
        最后一次尝试的异常 (由调用方转为友好提示)
    """
    url = f"{MNEMOS_API_URL}{path}"
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 2):  # 首次 + MAX_RETRIES 次重试
        try:
            headers = {"X-API-Key": MNEMOS_API_KEY} if MNEMOS_API_KEY else {}
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers) as client:
                if method == "GET":
                    response = await client.get(url)
                else:
                    response = await client.post(url, json=json_body)
                response.raise_for_status()
                return response.json()

        except httpx.HTTPStatusError as exc:
            # 4xx 错误不重试 (客户端问题)，5xx 可重试
            if exc.response.status_code < 500:
                raise
            last_exc = exc
            logger.warning(
                f"Attempt {attempt} failed (HTTP {exc.response.status_code}), retrying..."
            )
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            last_exc = exc
            logger.warning(f"Attempt {attempt} failed ({type(exc).__name__}), retrying...")

    # 所有重试均失败
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# 工具 1: 写入记忆
# ---------------------------------------------------------------------------
@mcp.tool()
async def mnemos_write(
    content: str,
    event_type: str = "message",
) -> dict[str, Any]:
    """写入一条记忆到 Mnemos 系统。

    适用场景: 用户表达偏好、事实、想被记住的信息时调用。
    例如用户说"帮我记住我喜欢喝咖啡"。

    Args:
        content: 要记忆的文本内容 (原始文本)
        event_type: 事件类型，可选 message / action / system，默认 message

    Returns:
        包含 event_id 和写入状态的字典
    """
    logger.info(
        "mnemos_write: tenant=%s, user=%s, agent=%s, type=%s",
        MNEMOS_TENANT_ID,
        MNEMOS_USER_ID,
        MNEMOS_AGENT_ID,
        event_type,
    )

    try:
        # 注意: API 的 content 字段是 dict，需包装原始文本
        result = await _request(
            "POST",
            "/api/v1/write",
            json_body={
                "tenant_id": MNEMOS_TENANT_ID,
                "user_id": MNEMOS_USER_ID,
                "agent_id": MNEMOS_AGENT_ID,
                "event_type": event_type,
                "content": {"role": "user", "text": content},
            },
        )
        logger.info(f"Memory written: event_id={result.get('event_id')}")
        return {
            "success": True,
            "event_id": result.get("event_id"),
            "status": result.get("status"),
            "agent_id": result["agent_id"],
            "extraction_queued": result.get("extraction_queued"),
            "message": "记忆已成功写入，正在后台抽取结构化信息",
        }
    except Exception as exc:
        msg = _friendly_error(exc)
        logger.error(f"mnemos_write failed: {msg}")
        return {"success": False, "error": str(exc), "message": f"写入记忆失败:\n{msg}"}


# ---------------------------------------------------------------------------
# 工具 2: 召回记忆
# ---------------------------------------------------------------------------
@mcp.tool()
async def mnemos_recall(
    query: str,
    limit: int = 10,
    min_confidence: float = 0.5,
) -> dict[str, Any]:
    """从 Mnemos 系统召回与查询相关的记忆。

    适用场景: 需要回忆用户过往信息时调用。
    例如用户问"我之前说喜欢喝什么？"。

    Args:
        query: 查询文本
        limit: 返回结果的最大数量 (默认 10)
        min_confidence: 最小置信度阈值 0-1 (默认 0.5)

    Returns:
        包含召回记忆列表的字典
    """
    logger.info(
        "mnemos_recall: tenant=%s, user=%s, agent=%s, query=%s",
        MNEMOS_TENANT_ID,
        MNEMOS_USER_ID,
        MNEMOS_AGENT_ID,
        query[:50],
    )

    try:
        result = await _request(
            "POST",
            "/api/v1/recall",
            json_body={
                "tenant_id": MNEMOS_TENANT_ID,
                "user_id": MNEMOS_USER_ID,
                "agent_id": MNEMOS_AGENT_ID,
                "query": query,
                "limit": limit,
                "min_confidence": min_confidence,
            },
        )
        # 注意: API 响应字段是 memories / total，不是 results
        memories = result.get("memories", [])
        logger.info(f"Recalled {len(memories)} memories")
        return {
            "success": True,
            "count": result.get("total", len(memories)),
            "memories": memories,
            "detected_intent": result.get("detected_intent"),
            "retrieval_strategy": result.get("retrieval_strategy"),
            "message": f"成功召回 {len(memories)} 条记忆",
        }
    except Exception as exc:
        msg = _friendly_error(exc)
        logger.error(f"mnemos_recall failed: {msg}")
        return {"success": False, "error": str(exc), "message": f"召回记忆失败:\n{msg}"}


# ---------------------------------------------------------------------------
# 工具 3: 查看证据链 (源事件)
# ---------------------------------------------------------------------------
@mcp.tool()
async def mnemos_get_evidence(memory_id: int) -> dict[str, Any]:
    """查看指定记忆的证据链 (源事件及上下文)。

    适用场景: 用户想知道"这条记忆是根据什么得出的"时调用。

    Args:
        memory_id: 记忆 ID

    Returns:
        包含记忆内容和源事件的字典
    """
    logger.info(f"mnemos_get_evidence: memory_id={memory_id}")

    try:
        # 注意: 实际路径是 /sources，返回源事件信息
        result = await _request(
            "GET",
            f"/api/v1/evidence/{memory_id}",
        )
        source_events = result.get("source_events", [])
        logger.info(f"Retrieved {len(source_events)} source events for memory {memory_id}")
        return {
            "success": True,
            "memory_id": result.get("memory_id"),
            "memory_content": result.get("memory_content"),
            "memory_type": result.get("memory_type"),
            "confidence": result.get("confidence"),
            "source_events": source_events,
            "message": f"成功获取证据链，共 {len(source_events)} 条源事件",
        }
    except Exception as exc:
        msg = _friendly_error(exc)
        logger.error(f"mnemos_get_evidence failed: {msg}")
        return {"success": False, "error": str(exc), "message": f"获取证据链失败:\n{msg}"}


# ---------------------------------------------------------------------------
# 工具 4: 标记反馈
# ---------------------------------------------------------------------------
@mcp.tool()
async def mnemos_report_feedback(
    memory_id: int,
    feedback_type: str,
    comment: str = "",
) -> dict[str, Any]:
    """对某条记忆标记反馈，用于触发人工复核或修正。

    适用场景: 用户指出某条记忆有误、已过时或冲突时调用。

    Args:
        memory_id: 记忆 ID
        feedback_type: 反馈类型，必须是以下之一:
            - incorrect: 记忆内容错误
            - outdated: 记忆已过时
            - conflict: 记忆存在冲突
            - correct: 记忆正确 (正向反馈)
        comment: 可选的备注说明

    Returns:
        包含反馈提交状态的字典
    """
    logger.info(f"mnemos_report_feedback: memory_id={memory_id}, type={feedback_type}")

    valid_types = {"incorrect", "outdated", "conflict", "correct"}
    if feedback_type not in valid_types:
        return {
            "success": False,
            "error": "InvalidFeedbackType",
            "message": (
                f"反馈类型 '{feedback_type}' 无效。"
                f"必须是以下之一: {', '.join(sorted(valid_types))}"
            ),
        }

    try:
        # MCP 使用租户凭证接口，不能调用要求 X-Admin-Key 的运营端接口。
        result = await _request(
            "POST",
            "/api/v1/feedback",
            json_body={
                "memory_id": memory_id,
                "feedback_type": feedback_type,
                "comment": comment or None,
            },
        )
        logger.info(f"Feedback submitted: id={result.get('id')}")
        return {
            "success": True,
            "feedback_id": result.get("id"),
            "status": result.get("status"),
            "message": "反馈已成功提交，感谢你的反馈",
        }
    except Exception as exc:
        msg = _friendly_error(exc)
        logger.error(f"mnemos_report_feedback failed: {msg}")
        return {"success": False, "error": str(exc), "message": f"提交反馈失败:\n{msg}"}


# ---------------------------------------------------------------------------
# 工具 5: 健康检查
# ---------------------------------------------------------------------------
@mcp.tool()
async def mnemos_health() -> dict[str, Any]:
    """检查 Mnemos 系统的健康状态。

    适用场景: 排查连接问题、确认服务是否可用时调用。

    Returns:
        包含系统健康状态的字典
    """
    logger.info("mnemos_health")

    try:
        # 注意: 健康检查路径是 /health (非 /api/v1 前缀)
        result = await _request("GET", "/health")
        logger.info(f"Health check: {result.get('status')}")
        return {
            "success": True,
            "status": result.get("status", "unknown"),
            "version": result.get("version"),
            "services": result.get("services", {}),
            "api_url": MNEMOS_API_URL,
            "tenant_id": MNEMOS_TENANT_ID,
            "message": f"系统状态: {result.get('status', 'unknown')}",
        }
    except Exception as exc:
        msg = _friendly_error(exc)
        logger.error(f"mnemos_health failed: {msg}")
        # 优雅降级: 健康检查失败时仍返回结构化信息，方便用户排查
        return {
            "success": False,
            "status": "unreachable",
            "api_url": MNEMOS_API_URL,
            "error": str(exc),
            "message": f"系统健康检查失败:\n{msg}",
        }


# ---------------------------------------------------------------------------
# 服务器入口
# ---------------------------------------------------------------------------
def main() -> int:
    """启动 MCP Server (stdio 传输)。"""
    try:
        logger.info("Starting Mnemos MCP Server...")
        logger.info(f"API URL: {MNEMOS_API_URL}")
        logger.info(f"Default Tenant ID: {MNEMOS_TENANT_ID}")
        mcp.run(transport="stdio")
        return 0
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
        return 0
    except Exception as exc:
        logger.error(f"Server error: {exc}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
