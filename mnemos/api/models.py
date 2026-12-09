"""API Pydantic 模型定义

定义 API 请求和响应的数据模型:
- WriteRequest / WriteResponse
- RecallRequest / RecallResponse
- HealthCheckResponse
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from mnemos.core.agent_scope import DEFAULT_AGENT_ID, validate_agent_id

# ============================================================================
# 写入相关模型
# ============================================================================


class WriteRequest(BaseModel):
    """写入请求模型"""

    tenant_id: str = Field(
        ...,
        description="租户 ID",
        min_length=1,
        max_length=128,
        examples=["tenant_001"],
    )
    user_id: str = Field(
        ...,
        description="用户 ID",
        min_length=1,
        max_length=128,
        examples=["user_12345"],
    )
    agent_id: str = Field(
        DEFAULT_AGENT_ID,
        description="当前 Agent ID；由接入应用绑定",
        max_length=128,
    )
    event_id: Optional[UUID] = Field(
        None,
        description="事件 ID (可选,自动生成)",
        examples=["123e4567-e89b-12d3-a456-426614174000"],
    )
    session_id: Optional[str] = Field(
        None,
        description="会话 ID (可选)",
        max_length=128,
        examples=["session_abc123"],
    )
    event_type: str = Field(
        ...,
        description="事件类型: message, action, system",
        examples=["message"],
    )
    content: Dict[str, Any] = Field(
        ...,
        description="事件内容",
        examples=[
            {
                "role": "user",
                "text": "我喜欢吃苹果",
                "metadata": {"source": "chat"},
            }
        ],
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="可选元数据",
        examples=[{"client": "web", "version": "1.0.0"}],
    )

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, v: str) -> str:
        """验证事件类型"""
        valid_types = {"message", "action", "system"}
        if v not in valid_types:
            raise ValueError(f"event_type 必须是以下之一: {valid_types}")
        return v

    @field_validator("agent_id")
    @classmethod
    def validate_agent(cls, value: str) -> str:
        return validate_agent_id(value)

    @field_validator("content")
    @classmethod
    def validate_content(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """验证内容不为空"""
        if not v:
            raise ValueError("content 不能为空")
        return v

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
                    "tenant_id": "tenant_001",
                    "user_id": "user_12345",
                    "event_type": "message",
                    "content": {
                        "role": "user",
                        "text": "我喜欢吃苹果和香蕉",
                        "timestamp": "2024-01-01T12:00:00Z",
                    },
                    "session_id": "session_abc123",
                    "metadata": {"client": "web"},
                }
            ]
        }
    }


class WriteResponse(BaseModel):
    """写入响应模型"""

    event_id: UUID = Field(..., description="事件 ID")
    agent_id: str = Field(DEFAULT_AGENT_ID, description="事件所属 Agent")
    status: str = Field(..., description="状态: accepted", examples=["accepted"])
    extraction_queued: bool = Field(..., description="是否已加入抽取队列")
    created_at: datetime = Field(..., description="创建时间")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "event_id": "123e4567-e89b-12d3-a456-426614174000",
                    "status": "accepted",
                    "extraction_queued": True,
                    "created_at": "2024-01-01T12:00:00Z",
                }
            ]
        }
    }


# ============================================================================
# 召回相关模型
# ============================================================================


class TimeRangeModel(BaseModel):
    """时间范围模型"""

    start: Optional[datetime] = Field(
        None,
        description="开始时间 (ISO 8601 格式)",
        examples=["2024-01-01T00:00:00Z"],
    )
    end: Optional[datetime] = Field(
        None,
        description="结束时间 (ISO 8601 格式)",
        examples=["2024-12-31T23:59:59Z"],
    )

    @field_validator("end")
    @classmethod
    def validate_time_range(cls, v: Optional[datetime], info) -> Optional[datetime]:
        """验证时间范围"""
        if v is not None and info.data.get("start") is not None:
            if v <= info.data["start"]:
                raise ValueError("end 必须大于 start")
        return v


class RecallRequest(BaseModel):
    """召回请求模型"""

    tenant_id: str = Field(
        ...,
        description="租户 ID",
        min_length=1,
        max_length=128,
        examples=["tenant_001"],
    )
    user_id: str = Field(
        ...,
        description="用户 ID",
        min_length=1,
        max_length=128,
        examples=["user_12345"],
    )
    agent_id: str = Field(
        DEFAULT_AGENT_ID,
        description="只召回当前 Agent 可见的记忆",
        max_length=128,
    )
    query: str = Field(
        ...,
        description="查询文本",
        min_length=1,
        examples=["用户喜欢吃什么水果?"],
    )
    limit: int = Field(
        10,
        description="返回数量限制",
        ge=1,
        le=100,
        examples=[10],
    )
    min_confidence: Optional[float] = Field(
        None,
        description="最低置信度过滤（不指定时使用意图路由策略）",
        ge=0.0,
        le=1.0,
        examples=[0.5],
    )
    time_range: Optional[TimeRangeModel] = Field(
        None,
        description="时间范围过滤 (可选)",
    )
    token_budget: Optional[int] = Field(
        None,
        description="Token 预算上限 (可选)",
        ge=0,
        examples=[4000],
    )

    @field_validator("agent_id")
    @classmethod
    def validate_agent(cls, value: str) -> str:
        return validate_agent_id(value)

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
                    "tenant_id": "tenant_001",
                    "user_id": "user_12345",
                    "query": "用户喜欢吃什么水果?",
                    "limit": 10,
                    "min_confidence": 0.5,
                }
            ]
        }
    }


class SourceReference(BaseModel):
    """证据来源引用模型"""

    event_ids: List[UUID] = Field(..., description="原始事件 ID 列表")
    created_at: datetime = Field(..., description="记忆创建时间")


class OriginalSourceEvent(BaseModel):
    """Original L0 event linked to a selected memory."""

    event_id: UUID
    event_type: str
    content: Dict[str, Any]
    created_at: datetime


class OriginalSourceSpan(BaseModel):
    """Verifiable character offsets into an original event field."""

    event_id: UUID
    field: str
    start: int
    end: int
    quote: str
    match: Literal["value", "memory_content", "lexical_overlap", "source_link"]


class ValidPeriod(BaseModel):
    """记忆记录版本的有效期，不是事实成立的时间。"""

    from_time: datetime = Field(..., alias="from", description="记录版本生效时间")
    to_time: Optional[datetime] = Field(
        None, alias="to", description="记录版本失效时间；null 表示记录未撤销"
    )

    model_config = {
        "populate_by_name": True,
    }


class MemoryItem(BaseModel):
    """记忆项模型"""

    memory_id: UUID = Field(..., description="记忆 ID")
    agent_id: str = Field(DEFAULT_AGENT_ID, description="记忆所属 Agent")
    content: str = Field(..., description="记忆内容")
    memory_type: str = Field(
        ...,
        description="记忆类型: fact, preference, event, profile, goal",
        examples=["preference"],
    )
    confidence: float = Field(..., description="置信度 [0, 1]", ge=0.0, le=1.0)
    source_ref: SourceReference = Field(..., description="证据来源引用")
    source_events: List[OriginalSourceEvent] = Field(
        default_factory=list, description="选中证据对应的 L0 原始事件"
    )
    source_spans: List[OriginalSourceSpan] = Field(default_factory=list)
    evidence_role: Literal["answer", "bridge", "partial", "contradiction", "unknown"] = "unknown"
    support_status: Literal["selected", "partial", "contradicted"] = Field(
        "selected", description="证据选择状态；partial 不证明完整主张，contradicted 表示相反证据"
    )
    valid_period: ValidPeriod = Field(..., description="记忆记录版本有效期")
    fact_time_scope: Optional[str] = Field(
        None, description="明确表达时才填写的事实时间视角"
    )
    fact_valid_from: Optional[datetime] = Field(None, description="事实成立的开始时间")
    fact_valid_to: Optional[datetime] = Field(None, description="事实成立的结束时间")
    assertion_status: Optional[str] = Field(None, description="明确表达的计划或事件状态")
    event_time_from: Optional[datetime] = Field(None, description="事件开始时间")
    event_time_to: Optional[datetime] = Field(None, description="事件结束时间")
    recall_score: Optional[float] = Field(
        None,
        description="召回分数 (可选)",
        ge=0.0,
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "memory_id": "123e4567-e89b-12d3-a456-426614174000",
                    "content": "用户喜欢吃苹果和香蕉",
                    "memory_type": "preference",
                    "confidence": 0.85,
                    "source_ref": {
                        "event_ids": ["223e4567-e89b-12d3-a456-426614174000"],
                        "created_at": "2024-01-01T12:00:00Z",
                    },
                    "valid_period": {
                        "from": "2024-01-01T12:00:00Z",
                        "to": None,
                    },
                    "recall_score": 0.92,
                }
            ]
        }
    }


class RecallResponse(BaseModel):
    """召回响应模型"""

    memories: List[MemoryItem] = Field(..., description="记忆列表")
    total: int = Field(..., description="返回的记忆数量")
    retrieval_strategy: str = Field(
        ...,
        description="使用的召回策略",
        examples=["semantic+keyword+temporal"],
    )
    detected_intent: Optional[str] = Field(
        None,
        description="检测到的查询意图: chat, task, review, unknown",
        examples=["task"],
    )
    intent_confidence: Optional[float] = Field(
        None,
        description="意图识别置信度 [0, 1]",
        ge=0.0,
        le=1.0,
        examples=[0.85],
    )
    estimated_tokens: Optional[int] = Field(
        None,
        description="估算的 token 数量",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "memories": [
                        {
                            "memory_id": "123e4567-e89b-12d3-a456-426614174000",
                            "content": "用户喜欢吃苹果和香蕉",
                            "memory_type": "preference",
                            "confidence": 0.85,
                            "source_ref": {
                                "event_ids": ["223e4567-e89b-12d3-a456-426614174000"],
                                "created_at": "2024-01-01T12:00:00Z",
                            },
                            "valid_period": {
                                "from": "2024-01-01T12:00:00Z",
                                "to": None,
                            },
                            "recall_score": 0.92,
                        }
                    ],
                    "total": 1,
                    "retrieval_strategy": "semantic+keyword+temporal",
                    "detected_intent": "task",
                    "intent_confidence": 0.85,
                    "estimated_tokens": 42,
                }
            ]
        }
    }


# ============================================================================
# 健康检查模型
# ============================================================================


class ServiceStatus(BaseModel):
    """服务状态模型"""

    status: str = Field(..., description="状态: healthy, degraded, unhealthy")
    message: Optional[str] = Field(None, description="状态消息")
    latency_ms: Optional[float] = Field(None, description="延迟 (毫秒)")


class HealthCheckResponse(BaseModel):
    """健康检查响应模型"""

    status: str = Field(..., description="总体状态: healthy, degraded, unhealthy")
    version: str = Field(..., description="应用版本")
    timestamp: datetime = Field(..., description="检查时间")
    services: Dict[str, ServiceStatus] = Field(..., description="各服务状态")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "status": "healthy",
                    "version": "0.1.0",
                    "timestamp": "2024-01-01T12:00:00Z",
                    "services": {
                        "database": {
                            "status": "healthy",
                            "latency_ms": 5.2,
                        },
                        "redis": {
                            "status": "healthy",
                            "latency_ms": 1.8,
                        },
                    },
                }
            ]
        }
    }


# ============================================================================
# 错误响应模型
# ============================================================================


class ErrorDetail(BaseModel):
    """错误详情模型"""

    field: Optional[str] = Field(None, description="错误字段 (如果适用)")
    message: str = Field(..., description="错误信息")
    type: Optional[str] = Field(None, description="错误类型")


class ErrorResponse(BaseModel):
    """错误响应模型"""

    error: str = Field(..., description="错误类型")
    message: str = Field(..., description="错误消息")
    details: Optional[List[ErrorDetail]] = Field(None, description="错误详情列表")
    request_id: Optional[str] = Field(None, description="请求 ID (用于追踪)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "error": "ValidationError",
                    "message": "请求参数验证失败",
                    "details": [
                        {
                            "field": "tenant_id",
                            "message": "tenant_id 不能为空",
                            "type": "value_error",
                        }
                    ],
                }
            ]
        }
    }
