"""Strict adapter for the pinned, separately deployed Mem0 OSS wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from mnemos.config.settings import settings
from mnemos.utils.model_usage import record_model_usage


@dataclass(frozen=True)
class BaselineMemory:
    content: str
    traceable: bool = False
    source_event_ids: tuple[str, ...] = ()


class ExternalOpenSourceBaseline:
    def __init__(self) -> None:
        if not settings.eval_open_source_url:
            raise RuntimeError(
                "未配置 EVAL_OPEN_SOURCE_URL，无法运行代表性开源记忆系统基线"
            )
        self.base_url = settings.eval_open_source_url.rstrip("/")
        self.headers = (
            {"Authorization": f"Bearer {settings.eval_open_source_api_key}"}
            if settings.eval_open_source_api_key
            else {}
        )

    async def check_identity(self) -> dict[str, Any]:
        """Verify the configured service and pinned implementation before a run."""
        async with httpx.AsyncClient(
            timeout=settings.eval_open_source_timeout
        ) as client:
            response = await client.get(
                f"{self.base_url}/health",
                headers=self.headers,
            )
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("外部基线 /health 未返回 JSON 对象")
        actual_name = payload.get("baseline")
        actual_version = payload.get("version")
        if payload.get("status") != "ok" or payload.get("ready") is not True:
            raise RuntimeError("外部基线尚未就绪")
        if actual_name != settings.eval_open_source_name:
            raise RuntimeError(
                "外部基线身份不匹配："
                f"期望 {settings.eval_open_source_name!r}，实际 {actual_name!r}"
            )
        if actual_version != settings.eval_open_source_version:
            raise RuntimeError(
                "外部基线版本不匹配："
                f"期望 {settings.eval_open_source_version!r}，实际 {actual_version!r}"
            )
        return payload

    @staticmethod
    def _record_usage(payload: Any) -> None:
        """Accept measured provider usage returned by the baseline wrapper."""
        if not isinstance(payload, dict):
            raise RuntimeError("外部基线响应不是 JSON 对象，无法核算模型成本")
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            raise RuntimeError("外部基线响应缺少 usage，已停止评测以避免低估成本")
        missing_usage_calls = usage.get("missing_usage_calls", 0)
        if isinstance(missing_usage_calls, int) and missing_usage_calls > 0:
            raise RuntimeError(
                "外部基线存在未返回 usage 的模型请求，已停止评测以避免低估成本"
            )
        required_usage = (
            "llm_calls",
            "embedding_calls",
            "prompt_tokens",
            "completion_tokens",
            "embedding_tokens",
            "missing_usage_calls",
        )
        if any(
            not isinstance(usage.get(key), int) or usage[key] < 0
            for key in required_usage
        ):
            raise RuntimeError("外部基线 usage 字段缺失或无效，无法核算模型成本")
        record_model_usage(
            kind="baseline",
            calls=usage["llm_calls"],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
        )
        record_model_usage(
            kind="embedding",
            calls=usage["embedding_calls"],
            prompt_tokens=usage["embedding_tokens"],
        )

    async def write(
        self,
        *,
        event_id: str,
        tenant_id: str,
        user_id: str,
        session_id: str | None,
        content: dict[str, Any],
        event_type: str,
        metadata: dict[str, Any] | None,
        timestamp: datetime,
    ) -> None:
        async with httpx.AsyncClient(
            timeout=settings.eval_open_source_timeout
        ) as client:
            response = await client.post(
                f"{self.base_url}/write",
                headers=self.headers,
                json={
                    "event_id": event_id,
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "event_type": event_type,
                    "content": content,
                    "metadata": metadata,
                    "timestamp": timestamp.isoformat(),
                },
            )
            response.raise_for_status()
            self._record_usage(response.json())

    async def recall(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        limit: int,
    ) -> list[BaselineMemory]:
        async with httpx.AsyncClient(
            timeout=settings.eval_open_source_timeout
        ) as client:
            response = await client.post(
                f"{self.base_url}/recall",
                headers=self.headers,
                json={
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "query": query,
                    "limit": limit,
                },
            )
            response.raise_for_status()
            payload = response.json()
            self._record_usage(payload)
        rows = payload.get("memories")
        if not isinstance(rows, list):
            raise RuntimeError("Mem0 包装器响应缺少 memories 数组")
        memories: list[BaselineMemory] = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("content"), str):
                raise RuntimeError("Mem0 包装器返回了不符合契约的 memory 对象")
            raw_sources = row.get("source_event_ids", [])
            if not isinstance(raw_sources, list) or not all(
                isinstance(item, str) for item in raw_sources
            ):
                raise RuntimeError("Mem0 包装器 source_event_ids 必须是字符串数组")
            source_event_ids = tuple(raw_sources)
            memories.append(
                BaselineMemory(
                    content=row["content"],
                    traceable=bool(source_event_ids),
                    source_event_ids=source_event_ids,
                )
            )
        return memories
