"""API 客户端封装"""

from typing import Any, Dict, List, Optional

import httpx


class ApiClient:
    """Mnemos API 客户端

    封装所有与 API 的交互，提供友好的错误处理
    """

    def __init__(
        self,
        api_url: str,
        api_key: Optional[str] = None,
        admin_key: Optional[str] = None,
        timeout: float = 30.0,
        verbose: bool = False,
    ):
        """初始化 API 客户端

        Args:
            api_url: API 基础 URL
            timeout: 请求超时时间（秒）
            verbose: 是否显示详细信息
        """
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout
        self.verbose = verbose
        headers: Dict[str, str] = {}
        if api_key:
            headers["X-API-Key"] = api_key
        if admin_key:
            headers["X-Admin-Key"] = admin_key
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def __enter__(self) -> "ApiClient":
        """支持 context manager"""
        return self

    def __exit__(self, *args: Any) -> None:
        """关闭客户端"""
        self.client.close()

    def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """发送 HTTP 请求

        Args:
            method: HTTP 方法
            endpoint: API 端点
            **kwargs: 其他请求参数

        Returns:
            响应数据

        Raises:
            ApiError: API 请求失败
        """
        url = f"{self.api_url}{endpoint}"

        try:
            if self.verbose:
                import click
                click.echo(f"→ {method.upper()} {url}", err=True)

            response = self.client.request(method, url, **kwargs)

            if self.verbose:
                import click
                click.echo(f"← {response.status_code}", err=True)

            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as e:
            # HTTP 错误
            try:
                error_data = e.response.json()
                message = error_data.get("detail", {}).get("message", str(e))
            except Exception:
                message = str(e)

            raise ApiError(
                f"API 请求失败 ({e.response.status_code}): {message}",
                status_code=e.response.status_code,
            ) from e

        except httpx.ConnectError as e:
            # 连接错误
            raise ApiError(
                f"无法连接到 API 服务器 ({self.api_url})\n"
                f"请确保:\n"
                f"  1. API 服务正在运行\n"
                f"  2. API 地址正确\n"
                f"  3. 网络连接正常",
                status_code=0,
            ) from e

        except httpx.TimeoutException as e:
            # 超时错误
            raise ApiError(
                f"API 请求超时 (>{self.timeout}s)\n"
                f"请尝试:\n"
                f"  1. 增加超时时间\n"
                f"  2. 检查 API 服务状态",
                status_code=0,
            ) from e

        except Exception as e:
            # 其他错误
            raise ApiError(f"API 请求失败: {e}", status_code=0) from e

    def write(
        self,
        tenant_id: str,
        user_id: str,
        content: Dict[str, Any],
        event_type: str = "message",
        event_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        agent_id: str = "default",
    ) -> Dict[str, Any]:
        """写入记忆

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            content: 内容
            event_type: 事件类型
            event_id: 事件 ID（可选）
            session_id: 会话 ID（可选）
            metadata: 元数据（可选）
            agent_id: 接入方 Agent ID

        Returns:
            写入结果
        """
        payload = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "agent_id": agent_id,
            "event_type": event_type,
            "content": content,
        }

        if event_id:
            payload["event_id"] = event_id
        if session_id:
            payload["session_id"] = session_id
        if metadata:
            payload["metadata"] = metadata

        return self._request("POST", "/api/v1/write", json=payload)

    def recall(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        limit: int = 10,
        min_confidence: float = 0.5,
        time_range: Optional[Dict[str, str]] = None,
        token_budget: Optional[int] = None,
        agent_id: str = "default",
    ) -> Dict[str, Any]:
        """召回记忆

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            query: 查询文本
            limit: 最大返回数量
            min_confidence: 最小置信度
            time_range: 时间范围
            token_budget: Token 预算
            agent_id: 只召回该 Agent 的记忆

        Returns:
            召回结果
        """
        payload = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "agent_id": agent_id,
            "query": query,
            "limit": limit,
            "min_confidence": min_confidence,
        }

        if time_range:
            payload["time_range"] = time_range
        if token_budget:
            payload["token_budget"] = token_budget

        return self._request("POST", "/api/v1/recall", json=payload)

    def get_evidence(self, memory_id: int) -> Dict[str, Any]:
        """获取证据链

        Args:
            memory_id: 记忆 ID

        Returns:
            证据链数据
        """
        return self._request("GET", f"/api/v1/admin/evidence/{memory_id}")

    def report_feedback(
        self,
        memory_id: int,
        feedback_type: str,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """报告反馈

        Args:
            memory_id: 记忆 ID
            feedback_type: 反馈类型
            comment: 反馈评论（可选）

        Returns:
            反馈结果
        """
        payload = {
            "memory_id": memory_id,
            "feedback_type": feedback_type,
        }

        if comment:
            payload["comment"] = comment

        return self._request("POST", "/api/v1/admin/feedback", json=payload)

    def health(self) -> Dict[str, Any]:
        """健康检查

        Returns:
            健康状态
        """
        return self._request("GET", "/api/v1/health")

    def stats(
        self,
        tenant_id: str,
        user_id: Optional[str] = None,
        since: Optional[str] = None,
    ) -> Dict[str, Any]:
        """获取统计信息

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID（可选）
            since: 起始时间（可选）

        Returns:
            统计信息
        """
        params = {"tenant_id": tenant_id}

        if user_id:
            params["user_id"] = user_id
        if since:
            params["since"] = since

        return self._request("GET", "/api/v1/admin/stats", params=params)


class ApiError(Exception):
    """API 错误异常"""

    def __init__(self, message: str, status_code: int = 0):
        """初始化异常

        Args:
            message: 错误消息
            status_code: HTTP 状态码
        """
        super().__init__(message)
        self.message = message
        self.status_code = status_code
