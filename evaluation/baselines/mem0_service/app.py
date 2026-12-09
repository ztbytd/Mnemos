"""Thin, measurable HTTP wrapper around a pinned Mem0 OSS release.

The wrapper deliberately exposes only the two operations required by Mnemos'
formal evaluation.  Mem0's provider calls are routed through an internal proxy
so token usage comes from actual upstream responses instead of text estimates.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


MEM0_OSS_VERSION = "2.0.20"


def _non_negative_int(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


@dataclass(frozen=True)
class UsageSnapshot:
    llm_calls: int = 0
    embedding_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_tokens: int = 0
    missing_usage_calls: int = 0

    def subtract(self, previous: "UsageSnapshot") -> "UsageSnapshot":
        return UsageSnapshot(
            llm_calls=self.llm_calls - previous.llm_calls,
            embedding_calls=self.embedding_calls - previous.embedding_calls,
            prompt_tokens=self.prompt_tokens - previous.prompt_tokens,
            completion_tokens=self.completion_tokens - previous.completion_tokens,
            embedding_tokens=self.embedding_tokens - previous.embedding_tokens,
            missing_usage_calls=self.missing_usage_calls
            - previous.missing_usage_calls,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "llm_calls": self.llm_calls,
            "embedding_calls": self.embedding_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embedding_tokens": self.embedding_tokens,
            "missing_usage_calls": self.missing_usage_calls,
        }


class UsageMeter:
    """Thread-safe accumulation of usage returned by the real provider."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = UsageSnapshot()

    def snapshot(self) -> UsageSnapshot:
        with self._lock:
            return self._snapshot

    def record(self, endpoint: str, payload: Any) -> None:
        usage = payload.get("usage") if isinstance(payload, dict) else None
        is_embedding = endpoint.rstrip("/") == "embeddings"
        has_required_usage = isinstance(usage, dict) and (
            "prompt_tokens" in usage
            if is_embedding
            else "prompt_tokens" in usage and "completion_tokens" in usage
        )
        with self._lock:
            current = self._snapshot
            if not has_required_usage:
                self._snapshot = UsageSnapshot(
                    llm_calls=current.llm_calls + (0 if is_embedding else 1),
                    embedding_calls=current.embedding_calls + (1 if is_embedding else 0),
                    prompt_tokens=current.prompt_tokens,
                    completion_tokens=current.completion_tokens,
                    embedding_tokens=current.embedding_tokens,
                    missing_usage_calls=current.missing_usage_calls + 1,
                )
                return

            assert isinstance(usage, dict)
            prompt = _non_negative_int(usage.get("prompt_tokens", 0))
            completion = _non_negative_int(usage.get("completion_tokens", 0))
            self._snapshot = UsageSnapshot(
                llm_calls=current.llm_calls + (0 if is_embedding else 1),
                embedding_calls=current.embedding_calls + (1 if is_embedding else 0),
                prompt_tokens=current.prompt_tokens + (0 if is_embedding else prompt),
                completion_tokens=current.completion_tokens
                + (0 if is_embedding else completion),
                embedding_tokens=current.embedding_tokens
                + (prompt if is_embedding else 0),
                missing_usage_calls=current.missing_usage_calls,
            )


class WriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    session_id: str | None = None
    event_type: str = Field(min_length=1)
    content: dict[str, Any]
    metadata: dict[str, Any] | None = None
    timestamp: AwareDatetime


class RecallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)


def mem0_user_scope(tenant_id: str, user_id: str) -> str:
    """Create a whitespace-free, collision-resistant Mem0 user scope."""
    digest = hashlib.sha256(f"{tenant_id}\0{user_id}".encode("utf-8")).hexdigest()
    return f"mnemos-{digest}"


def extract_rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    rows = payload.get("results", [])
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def source_event_ids(row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return []
    raw = metadata.get("mnemos_source_event_ids") or metadata.get("mnemos_event_id")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(item) for item in raw if isinstance(item, (str, int))]
    return []


def _usage_delta(app: FastAPI, before: UsageSnapshot) -> dict[str, int]:
    delta = app.state.usage_meter.snapshot().subtract(before)
    if app.state.require_usage and delta.missing_usage_calls:
        raise HTTPException(
            status_code=502,
            detail="Upstream model response omitted usage; formal cost accounting aborted",
        )
    return delta.to_dict()


def _upstream_for_endpoint(provider_path: str) -> tuple[str, str]:
    if provider_path == "chat/completions":
        prefix = "MEM0_UPSTREAM_LLM"
    elif provider_path == "embeddings":
        prefix = "MEM0_UPSTREAM_EMBEDDING"
    else:
        raise HTTPException(status_code=404, detail="Unsupported provider endpoint")
    return os.environ[f"{prefix}_BASE_URL"].rstrip("/"), os.environ[f"{prefix}_API_KEY"]


def _build_memory() -> Any:
    from mem0 import Memory

    data_dir = Path(os.getenv("MEM0_DATA_DIR", "/data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    proxy_base_url = os.getenv(
        "MEM0_INTERNAL_OPENAI_BASE_URL",
        "http://127.0.0.1:8080/_provider/v1",
    )
    model = os.environ["MEM0_LLM_MODEL"]
    embedding_model = os.environ["MEM0_EMBEDDING_MODEL"]
    embedding_dimensions = int(os.getenv("MEM0_EMBEDDING_DIMENSIONS", "3072"))
    config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "mnemos_mem0_v2_0_20",
                "embedding_model_dims": embedding_dimensions,
                "path": str(data_dir / "qdrant"),
                "on_disk": True,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {
                "model": model,
                "api_key": "proxied-inside-mem0-wrapper",
                "openai_base_url": proxy_base_url,
                "temperature": 0.0,
                "reasoning_effort": os.getenv("MEM0_REASONING_EFFORT", "low"),
                "max_tokens": int(os.getenv("MEM0_LLM_MAX_TOKENS", "2000")),
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embedding_model,
                "api_key": "proxied-inside-mem0-wrapper",
                "openai_base_url": proxy_base_url,
                "embedding_dims": embedding_dimensions,
            },
        },
        "history_db_path": str(data_dir / "history.db"),
    }
    return Memory.from_config(config)


def require_wrapper_auth(authorization: str | None = Header(default=None)) -> None:
    expected = os.getenv("MEM0_WRAPPER_API_KEY", "")
    if not expected:
        return
    provided = authorization.removeprefix("Bearer ") if authorization else ""
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid baseline wrapper API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.usage_meter = UsageMeter()
    app.state.require_usage = os.getenv("MEM0_REQUIRE_USAGE", "true").lower() in {
        "1",
        "true",
        "yes",
    }
    app.state.memory = await asyncio.to_thread(_build_memory)
    yield


app = FastAPI(title="Mnemos Mem0 OSS Evaluation Baseline", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "baseline": "Mem0 OSS",
        "version": MEM0_OSS_VERSION,
        "ready": hasattr(app.state, "memory"),
    }


@app.post("/write", dependencies=[Depends(require_wrapper_auth)])
async def write_memory(request: WriteRequest) -> dict[str, Any]:
    text = request.content.get("text") or request.content.get("content")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(status_code=422, detail="content.text must be non-empty")
    role = str(request.content.get("role", "user"))
    if role not in {"user", "assistant", "system"}:
        role = "user"
    source_time = request.timestamp.isoformat()
    metadata = dict(request.metadata or {})
    metadata.update(
        {
            "mnemos_event_id": request.event_id,
            "mnemos_source_event_ids": [request.event_id],
            "mnemos_timestamp": source_time,
            "mnemos_event_type": request.event_type,
            "mnemos_tenant_id": request.tenant_id,
            "mnemos_user_id": request.user_id,
        }
    )
    if request.session_id:
        metadata["mnemos_session_id"] = request.session_id

    before = app.state.usage_meter.snapshot()
    result = await asyncio.to_thread(
        app.state.memory.add,
        # OSS 2.0.20 rejects add(timestamp=...) and does not expose metadata
        # to extraction. Keep each source clock in the conversation as well as
        # the per-call instructions; later turns retain their own time anchors.
        messages=[{"role": role, "content": f"[Source message timestamp: {source_time}]\n{text}"}],
        user_id=mem0_user_scope(request.tenant_id, request.user_id),
        metadata=metadata,
        infer=True,
        prompt=(
            f"This is a historical conversation replay. The new message was sent at {source_time}. "
            "Use its source timestamp (including timezone), not the runtime Current Date or "
            "Observation Date, to interpret today, yesterday, tomorrow and current states. "
            "Earlier messages retain their own source timestamps. Timestamp labels are "
            "context metadata, not personal facts. Do not invent an exact date when the "
            "source only supports an ambiguous weekday or a state without a date."
        ),
    )
    return {"results": extract_rows(result), "usage": _usage_delta(app, before)}


@app.post("/recall", dependencies=[Depends(require_wrapper_auth)])
async def recall_memory(request: RecallRequest) -> dict[str, Any]:
    before = app.state.usage_meter.snapshot()
    result = await asyncio.to_thread(
        app.state.memory.search,
        request.query,
        filters={"user_id": mem0_user_scope(request.tenant_id, request.user_id)},
        top_k=request.limit,
        threshold=0.0,
        rerank=False,
    )
    memories = []
    for row in extract_rows(result):
        content = row.get("memory") or row.get("text") or row.get("content")
        if not isinstance(content, str):
            continue
        memories.append(
            {
                "id": row.get("id"),
                "content": content,
                "source_event_ids": source_event_ids(row),
                "score": row.get("score"),
            }
        )
    return {"memories": memories, "usage": _usage_delta(app, before)}


@app.post("/_provider/v1/{provider_path:path}", include_in_schema=False)
async def provider_proxy(provider_path: str, request: Request) -> Response:
    upstream_base, upstream_key = _upstream_for_endpoint(provider_path)
    headers = {
        "Authorization": f"Bearer {upstream_key}",
        "Content-Type": request.headers.get("content-type", "application/json"),
    }
    timeout = float(os.getenv("MEM0_UPSTREAM_TIMEOUT", "120"))
    async with httpx.AsyncClient(timeout=timeout) as client:
        upstream = await client.post(
            f"{upstream_base}/{provider_path}",
            headers=headers,
            content=await request.body(),
        )
    if upstream.is_success:
        try:
            app.state.usage_meter.record(provider_path, upstream.json())
        except ValueError:
            app.state.usage_meter.record(provider_path, None)
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
    )
