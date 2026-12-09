"""SDK 数据类型定义"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class TimeRange(BaseModel):
    """时间范围"""

    start: datetime | None = None
    end: datetime | None = None


class WriteRequest(BaseModel):
    """写入请求"""

    tenant_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    event_id: str | None = None
    session_id: str | None = None
    event_type: Literal["message", "action", "system"] = "message"
    content: dict[str, Any] = Field(..., description="事件内容")
    metadata: dict[str, Any] | None = None

    @field_validator("content")
    @classmethod
    def validate_content(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not v:
            raise ValueError("content cannot be empty")
        return v


class WriteResponse(BaseModel):
    """写入响应"""

    event_id: str
    status: str
    extraction_queued: bool


class SourceRef(BaseModel):
    """证据来源引用"""

    event_ids: list[str]
    created_at: datetime


class ValidPeriod(BaseModel):
    """有效时间区间"""

    model_config = {"populate_by_name": True}

    from_time: datetime = Field(..., alias="from")
    to_time: datetime | None = Field(None, alias="to")


class Memory(BaseModel):
    """记忆对象"""

    memory_id: str
    content: str
    memory_type: Literal["fact", "preference", "event", "profile", "goal"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_ref: SourceRef
    valid_period: ValidPeriod


class RecallRequest(BaseModel):
    """召回请求"""

    tenant_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1)
    intent: Literal["chat", "task", "review"] | None = None
    limit: int = Field(10, ge=1, le=100)
    min_confidence: float = Field(0.5, ge=0.0, le=1.0)
    time_range: TimeRange | None = None


class RecallResponse(BaseModel):
    """召回响应"""

    memories: list[Memory]
    total: int
    retrieval_strategy: str
