"""Mnemos SDK 客户端实现"""

import asyncio
from typing import Any
from urllib.parse import urljoin

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from .exceptions import (
    MnemosConnectionError,
    MnemosAPIError,
    MnemosTimeoutError,
    MnemosValidationError,
)
from .types import (
    WriteRequest,
    WriteResponse,
    RecallRequest,
    RecallResponse,
)


class MnemosClient:
    """
    Mnemos 记忆系统客户端

    支持同步和异步两种使用模式。

    示例（同步）:
        >>> client = MnemosClient(base_url="http://localhost:8000")
        >>> client.write(tenant_id="test", user_id="user1", content={"text": "我喜欢吃苹果"})
        >>> memories = client.recall(tenant_id="test", user_id="user1", query="用户喜欢什么")

    示例（异步）:
        >>> async with MnemosClient(base_url="http://localhost:8000") as client:
        ...     await client.awrite(tenant_id="test", user_id="user1", content={"text": "我喜欢吃苹果"})
        ...     memories = await client.arecall(tenant_id="test", user_id="user1", query="用户喜欢什么")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        **kwargs: Any,
    ):
        """
        初始化 Mnemos 客户端

        Args:
            base_url: API 服务地址
            api_key: API 密钥（可选）
            timeout: 请求超时时间（秒）
            max_retries: 最大重试次数
            **kwargs: 传递给 httpx.Client 的其他参数
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries

        # 构建请求头
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["X-API-Key"] = api_key

        # 初始化 HTTP 客户端
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            **kwargs,
        )
        self._async_client: httpx.AsyncClient | None = None

    def __enter__(self) -> "MnemosClient":
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """上下文管理器退出"""
        self.close()

    async def __aenter__(self) -> "MnemosClient":
        """异步上下文管理器入口"""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """异步上下文管理器退出"""
        await self.aclose()

    def close(self) -> None:
        """关闭同步客户端连接"""
        self._client.close()

    async def aclose(self) -> None:
        """关闭异步客户端连接"""
        if self._async_client:
            await self._async_client.aclose()

    def _get_async_client(self) -> httpx.AsyncClient:
        """懒加载获取异步客户端"""
        if self._async_client is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["X-API-Key"] = self.api_key

            self._async_client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            )
        return self._async_client

    def _handle_response(self, response: httpx.Response) -> dict[str, Any]:
        """
        处理 HTTP 响应

        Raises:
            MnemosAPIError: API 返回错误
            MnemosValidationError: 输入验证错误
        """
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            # 尝试解析错误详情
            try:
                error_body = e.response.json()
                error_message = error_body.get("detail", str(e))
            except Exception:
                error_message = str(e)

            # 422 表示验证错误
            if e.response.status_code == 422:
                raise MnemosValidationError(error_message) from e

            raise MnemosAPIError(
                message=error_message,
                status_code=e.response.status_code,
                response_body=error_body if 'error_body' in locals() else None,
            ) from e

        return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        reraise=True,
    )
    def _request(
        self,
        method: str,
        endpoint: str,
        json_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        发送 HTTP 请求（带重试机制）

        Raises:
            MnemosConnectionError: 连接失败
            MnemosTimeoutError: 请求超时
            MnemosAPIError: API 错误
        """
        try:
            response = self._client.request(method, endpoint, json=json_data)
            return self._handle_response(response)
        except httpx.TimeoutException as e:
            raise MnemosTimeoutError(f"Request to {endpoint} timeout") from e
        except httpx.NetworkError as e:
            raise MnemosConnectionError(
                f"Failed to connect to {self.base_url}",
                original_error=e,
            ) from e

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        reraise=True,
    )
    async def _arequest(
        self,
        method: str,
        endpoint: str,
        json_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        发送异步 HTTP 请求（带重试机制）

        Raises:
            MnemosConnectionError: 连接失败
            MnemosTimeoutError: 请求超时
            MnemosAPIError: API 错误
        """
        client = self._get_async_client()
        try:
            response = await client.request(method, endpoint, json=json_data)
            return self._handle_response(response)
        except httpx.TimeoutException as e:
            raise MnemosTimeoutError(f"Request to {endpoint} timeout") from e
        except httpx.NetworkError as e:
            raise MnemosConnectionError(
                f"Failed to connect to {self.base_url}",
                original_error=e,
            ) from e

    # ========== 写入接口 ==========

    def write(
        self,
        tenant_id: str,
        user_id: str,
        content: dict[str, Any],
        event_id: str | None = None,
        session_id: str | None = None,
        event_type: str = "message",
        metadata: dict[str, Any] | None = None,
    ) -> WriteResponse:
        """
        写入新事件到记忆系统

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            content: 事件内容（必须包含有意义的数据）
            event_id: 事件 ID（可选，用于幂等）
            session_id: 会话 ID（可选）
            event_type: 事件类型（message/action/system）
            metadata: 元数据（可选）

        Returns:
            WriteResponse: 写入响应

        Raises:
            MnemosValidationError: 输入验证失败
            MnemosAPIError: API 调用失败
            MnemosConnectionError: 连接失败
            MnemosTimeoutError: 请求超时

        Example:
            >>> client.write(
            ...     tenant_id="myapp",
            ...     user_id="user123",
            ...     content={"role": "user", "text": "我喜欢吃苹果"}
            ... )
        """
        request = WriteRequest(
            tenant_id=tenant_id,
            user_id=user_id,
            content=content,
            event_id=event_id,
            session_id=session_id,
            event_type=event_type,  # type: ignore
            metadata=metadata,
        )

        response_data = self._request("POST", "/api/v1/write", request.model_dump())
        return WriteResponse(**response_data)

    async def awrite(
        self,
        tenant_id: str,
        user_id: str,
        content: dict[str, Any],
        event_id: str | None = None,
        session_id: str | None = None,
        event_type: str = "message",
        metadata: dict[str, Any] | None = None,
    ) -> WriteResponse:
        """
        异步写入新事件到记忆系统

        参数和返回值同 write()

        Example:
            >>> await client.awrite(
            ...     tenant_id="myapp",
            ...     user_id="user123",
            ...     content={"role": "user", "text": "我喜欢吃苹果"}
            ... )
        """
        request = WriteRequest(
            tenant_id=tenant_id,
            user_id=user_id,
            content=content,
            event_id=event_id,
            session_id=session_id,
            event_type=event_type,  # type: ignore
            metadata=metadata,
        )

        response_data = await self._arequest("POST", "/api/v1/write", request.model_dump())
        return WriteResponse(**response_data)

    # ========== 召回接口 ==========

    def recall(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        intent: str | None = None,
        limit: int = 10,
        min_confidence: float = 0.5,
        time_range: dict[str, Any] | None = None,
    ) -> RecallResponse:
        """
        召回相关记忆

        Args:
            tenant_id: 租户 ID
            user_id: 用户 ID
            query: 查询文本
            intent: 意图类型（chat/task/review，可选，自动判断）
            limit: 返回结果数量上限
            min_confidence: 最低置信度阈值
            time_range: 时间范围（可选，dict with "start" and "end" keys）

        Returns:
            RecallResponse: 召回响应，包含记忆列表

        Raises:
            MnemosValidationError: 输入验证失败
            MnemosAPIError: API 调用失败
            MnemosConnectionError: 连接失败
            MnemosTimeoutError: 请求超时

        Example:
            >>> response = client.recall(
            ...     tenant_id="myapp",
            ...     user_id="user123",
            ...     query="用户喜欢什么水果？"
            ... )
            >>> for memory in response.memories:
            ...     print(f"{memory.content} (置信度: {memory.confidence})")
        """
        from .types import TimeRange

        request = RecallRequest(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query,
            intent=intent,  # type: ignore
            limit=limit,
            min_confidence=min_confidence,
            time_range=TimeRange(**time_range) if time_range else None,
        )

        response_data = self._request("POST", "/api/v1/recall", request.model_dump())
        return RecallResponse(**response_data)

    async def arecall(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        intent: str | None = None,
        limit: int = 10,
        min_confidence: float = 0.5,
        time_range: dict[str, Any] | None = None,
    ) -> RecallResponse:
        """
        异步召回相关记忆

        参数和返回值同 recall()

        Example:
            >>> response = await client.arecall(
            ...     tenant_id="myapp",
            ...     user_id="user123",
            ...     query="用户喜欢什么水果？"
            ... )
        """
        from .types import TimeRange

        request = RecallRequest(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query,
            intent=intent,  # type: ignore
            limit=limit,
            min_confidence=min_confidence,
            time_range=TimeRange(**time_range) if time_range else None,
        )

        response_data = await self._arequest("POST", "/api/v1/recall", request.model_dump())
        return RecallResponse(**response_data)

    # ========== 健康检查 ==========

    def health(self) -> dict[str, Any]:
        """
        检查服务健康状态

        Returns:
            dict: 健康状态信息

        Example:
            >>> status = client.health()
            >>> print(status["status"])
        """
        return self._request("GET", "/health")

    async def ahealth(self) -> dict[str, Any]:
        """
        异步检查服务健康状态

        Returns:
            dict: 健康状态信息
        """
        return await self._arequest("GET", "/health")
