"""SQLAlchemy ORM 模型定义

本模块定义了 Mnemos 记忆系统的核心数据模型:
- L0 层: RawEvent (原样存储层)
- L1 层: StructuredMemory (结构化记忆层)
- L2 层: VectorMemory (向量索引层)
- 辅助: ExtractionQueue (异步抽取队列)
"""

from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    cast,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID as PG_UUID
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import HALFVEC, Vector

from mnemos.storage.database import Base


EMBEDDING_DIMENSIONS = 3072


class Tenant(Base):
    """租户表: 接入 Mnemos 的系统实体

    设计原则:
    - 租户 = 一个接入系统 (如"对话助手 App")
    - 由运营方在后台开通/分配, 生成接入密钥
    - tenant_id 是对外业务标识 (记忆表按它隔离), name 供人阅读
    - 记忆表使用 tenant_id 做逻辑隔离；生产请求由接入密钥校验其租户归属
    """

    __tablename__ = "tenants"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 业务标识 (记忆表按此隔离, 全局唯一)
    tenant_id = Column(String(128), unique=True, nullable=False, index=True)

    # 展示名称
    name = Column(String(256), nullable=False)

    # 接入密钥 (运营方分配给接入方)
    api_key = Column(String(128), unique=True, nullable=False, index=True)

    # 描述 (可选)
    description = Column(Text, nullable=True)

    # 状态: active(启用) | disabled(禁用)
    status = Column(String(32), nullable=False, default="active", index=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    def __repr__(self) -> str:
        return f"<Tenant(id={self.id}, tenant_id={self.tenant_id}, status={self.status})>"


class RequestMetric(Base):
    """Runtime business request metrics for the operations dashboard."""

    __tablename__ = "request_metrics"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    tenant_id = Column(String(128), nullable=True, index=True)
    method = Column(String(8), nullable=False)
    path = Column(String(255), nullable=False)
    status_code = Column(Integer, nullable=False)
    latency_ms = Column(Float, nullable=False)
    route_class = Column(
        String(32), nullable=False, default="ordinary", server_default="ordinary"
    )
    warning_threshold_ms = Column(Float, nullable=True)
    critical_threshold_ms = Column(Float, nullable=True)
    recall_ms = Column(Float, nullable=True)
    chat_llm_ms = Column(Float, nullable=True)
    ttft_ms = Column(Float, nullable=True)
    l0_write_ms = Column(Float, nullable=True)
    embedding_ms = Column(Float, nullable=True)
    embedding_request_count = Column(Integer, nullable=False, default=0)
    embedding_text_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

    __table_args__ = (
        Index("idx_request_metrics_tenant_created", "tenant_id", "created_at"),
        Index("idx_request_metrics_created", "created_at"),
    )


class OperationAlert(Base):
    """Historical alerts generated from runtime request failures and latency."""

    __tablename__ = "operation_alerts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    severity = Column(String(16), nullable=False, index=True)
    alert_type = Column(String(64), nullable=False, index=True)
    message = Column(Text, nullable=False)
    tenant_id = Column(String(128), nullable=True, index=True)
    request_metric_id = Column(
        BigInteger,
        ForeignKey("request_metrics.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

    request_metric = relationship("RequestMetric")

    __table_args__ = (
        Index("idx_operation_alerts_created", "created_at"),
        Index("idx_operation_alerts_severity_created", "severity", "created_at"),
    )


class GovernanceAudit(Base):
    """Immutable audit trail for manual invalidation and rollback operations."""

    __tablename__ = "governance_audits"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    tenant_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=False, index=True)
    memory_id = Column(
        BigInteger,
        ForeignKey("structured_memories.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    action = Column(String(32), nullable=False, index=True)
    operator = Column(String(128), nullable=True)
    reason = Column(Text, nullable=True)
    before_state = Column(JSONB, nullable=False)
    after_state = Column(JSONB, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

    __table_args__ = (
        Index("idx_governance_audits_memory_created", "memory_id", "created_at"),
        Index("idx_governance_audits_tenant_created", "tenant_id", "created_at"),
    )


class EvaluationRun(Base):
    """Persistent evaluation execution and result record."""

    __tablename__ = "evaluation_runs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(String(36), unique=True, nullable=False, index=True)
    dataset = Column(String(255), nullable=False)
    mode = Column(String(32), nullable=False, default="full", index=True)
    status = Column(String(16), nullable=False, default="running", index=True)
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    finished_at = Column(DateTime(timezone=True), nullable=True)
    summary = Column(JSONB, nullable=True)
    result = Column(JSONB, nullable=True)
    error = Column(Text, nullable=True)

    __table_args__ = (Index("idx_evaluation_runs_started", "started_at"),)


class RawEvent(Base):
    """L0 原样层: 存储原始对话和事件

    设计原则:
    - 不做任何加工,作为证据链的最终来源
    - 使用 event_id 保证幂等性
    - 仅按 tenant/user/time 建立轻量索引
    """

    __tablename__ = "raw_events"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 业务键
    event_id = Column(PG_UUID(as_uuid=True), unique=True, nullable=False, default=uuid4, index=True)

    # 多租户隔离
    tenant_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=False, index=True)
    agent_id = Column(
        String(128), nullable=False, default="default", server_default="default"
    )
    session_id = Column(String(128), nullable=True)

    # 事件类型: message, action, system
    event_type = Column(String(32), nullable=False)

    # 原始内容 (JSON 格式,灵活存储)
    content = Column(JSONB, nullable=False)

    # 可选元数据 (使用 event_metadata 属性名避免与 SQLAlchemy 的 metadata 保留字段冲突)
    event_metadata = Column("metadata", JSONB, nullable=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

    # 索引定义
    __table_args__ = (
        Index("idx_raw_events_tenant_user", "tenant_id", "user_id"),
        Index("idx_raw_events_agent", "tenant_id", "user_id", "agent_id"),
        Index("idx_raw_events_created", "created_at", postgresql_using="btree"),
    )

    def __repr__(self) -> str:
        return f"<RawEvent(id={self.id}, event_id={self.event_id}, type={self.event_type})>"


class StructuredMemory(Base):
    """L1 结构化层: 存储抽取的结构化记忆

    设计原则:
    - 支持时效管理 (valid_from/valid_to)
    - 冲突时标记失效而非删除
    - 证据链追溯到 L0 原文
    """

    __tablename__ = "structured_memories"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 业务键
    memory_id = Column(PG_UUID(as_uuid=True), unique=True, nullable=False, default=uuid4, index=True)

    # 多租户隔离
    tenant_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=False, index=True)
    agent_id = Column(
        String(128), nullable=False, default="default", server_default="default"
    )

    # 记忆类型: fact, preference, event, profile, goal
    memory_type = Column(String(32), nullable=False, index=True)

    # 记忆内容
    content = Column(Text, nullable=False)
    structured_data = Column(JSONB, nullable=True)

    # 记忆记录的版本生命周期；不表示陈述在现实中何时成立。
    valid_from = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)
    valid_to = Column(DateTime(timezone=True), nullable=True, index=True)

    # 可选的事实时间线索；旧数据的 unknown 保留，不从写入时间推断。
    fact_time_scope = Column(String(16), nullable=True)
    fact_valid_from = Column(DateTime(timezone=True), nullable=True)
    fact_valid_to = Column(DateTime(timezone=True), nullable=True)
    # 陈述的确定性/进展与事件发生时间分别记录，不从记忆版本时间推断。
    assertion_status = Column(String(16), nullable=True)
    event_time_from = Column(DateTime(timezone=True), nullable=True)
    event_time_to = Column(DateTime(timezone=True), nullable=True)

    # 冲突追溯 (双向指针)
    supersedes_id = Column(BigInteger, ForeignKey("structured_memories.id"), nullable=True)
    superseded_by_id = Column(BigInteger, ForeignKey("structured_memories.id"), nullable=True)

    # 关系定义
    supersedes = relationship(
        "StructuredMemory",
        foreign_keys=[supersedes_id],
        remote_side="StructuredMemory.id",
        backref="superseded_by_memory",
        uselist=False,
    )
    superseded_by = relationship(
        "StructuredMemory",
        foreign_keys=[superseded_by_id],
        remote_side="StructuredMemory.id",
        backref="supersedes_memory",
        uselist=False,
    )

    # 证据链 (指向 raw_events.event_id)
    source_event_ids = Column(ARRAY(PG_UUID(as_uuid=True)), nullable=False)
    confidence = Column(Float, nullable=False, default=0.8, index=True)

    # 召回权重 (用于 L1→L2 晋升判断)
    recall_weight = Column(Float, nullable=False, default=1.0)
    recall_count = Column(Integer, nullable=False, default=0)
    last_recalled_at = Column(DateTime(timezone=True), nullable=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    # 关联到 L2 向量层
    vector_memory = relationship("VectorMemory", back_populates="memory", uselist=False, cascade="all, delete-orphan")

    # 索引定义
    __table_args__ = (
        Index("idx_structured_tenant_user", "tenant_id", "user_id"),
        Index("idx_structured_agent", "tenant_id", "user_id", "agent_id"),
        Index("idx_structured_valid", "valid_from", "valid_to"),
        Index("idx_structured_type", "memory_type"),
        Index("idx_structured_confidence", "confidence", postgresql_using="btree"),
        Index("idx_structured_fact_time_scope", "fact_time_scope"),
        # 优化有效记忆查询 (WHERE valid_to IS NULL)
        Index("idx_structured_tenant_user_valid", "tenant_id", "user_id", "valid_from", "valid_to",
              postgresql_where=Column("valid_to").is_(None)),
    )

    def __repr__(self) -> str:
        return f"<StructuredMemory(id={self.id}, memory_id={self.memory_id}, type={self.memory_type})>"

    def is_valid(self) -> bool:
        """判断记忆是否当前有效"""
        return self.valid_to is None


class VectorMemory(Base):
    """L2 向量层: 存储高召回价值记忆的向量表示

    设计原则:
    - 仅存储高召回价值的记忆,非全量向量化
    - 使用 pgvector 的 HNSW 索引加速相似度检索
    - 与 L1 结构化记忆关联
    """

    __tablename__ = "vector_memories"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 关联到 L1 结构化记忆
    memory_id = Column(BigInteger, ForeignKey("structured_memories.id", ondelete="CASCADE"), nullable=False, index=True)

    # 多租户隔离
    tenant_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=False, index=True)

    # 保存 text-embedding-3-large 的完整 3072 维单精度向量。
    embedding = Column(Vector(EMBEDDING_DIMENSIONS), nullable=False)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    # 关联到 L1 记忆
    memory = relationship("StructuredMemory", back_populates="vector_memory")

    # 索引定义
    __table_args__ = (
        Index("idx_vector_tenant_user", "tenant_id", "user_id"),
        # 3072 维超过 vector HNSW 的 2000 维上限，只在索引中转换为
        # halfvec；原始列仍保留全精度，检索结果会做精确重排。
        Index(
            "idx_vector_embedding",
            cast(embedding, HALFVEC(EMBEDDING_DIMENSIONS)).label("embedding"),
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )

    def __repr__(self) -> str:
        return f"<VectorMemory(id={self.id}, memory_id={self.memory_id})>"


class ExtractionQueue(Base):
    """异步抽取任务队列

    设计原则:
    - 解耦写入和抽取过程
    - 支持优先级和重试机制
    - 同一用户的任务保证顺序执行
    """

    __tablename__ = "extraction_queue"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 关联到原始事件
    event_id = Column(PG_UUID(as_uuid=True), nullable=False, index=True)

    # 多租户隔离
    tenant_id = Column(String(128), nullable=False)
    user_id = Column(String(128), nullable=False, index=True)

    # 任务状态: pending, processing, completed, failed
    status = Column(String(32), nullable=False, default="pending", index=True)

    # 优先级 (数字越大优先级越高)
    priority = Column(Integer, nullable=False, default=0, index=True)

    # 重试机制
    retry_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=3)
    error_message = Column(Text, nullable=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    last_dispatched_at = Column(DateTime(timezone=True), nullable=True, index=True)
    dispatch_count = Column(Integer, nullable=False, default=0)

    # Stage-level performance data for the latest processing attempt.
    queue_wait_ms = Column(Float, nullable=True)
    processing_ms = Column(Float, nullable=True)
    extraction_llm_ms = Column(Float, nullable=True)
    conflict_detection_ms = Column(Float, nullable=True)
    embedding_ms = Column(Float, nullable=True)
    embedding_request_count = Column(Integer, nullable=False, default=0)
    embedding_text_count = Column(Integer, nullable=False, default=0)

    # 索引定义
    __table_args__ = (
        Index("idx_extraction_status_priority", "status", "priority", "created_at",
              postgresql_using="btree"),
        Index("idx_extraction_user", "user_id", "created_at"),
        Index("idx_extraction_recovery", "status", "last_dispatched_at", "created_at"),
        Index(
            "uq_extraction_active_event",
            "event_id",
            unique=True,
            postgresql_where=Column("status").in_(("pending", "processing")),
        ),
    )

    def __repr__(self) -> str:
        return f"<ExtractionQueue(id={self.id}, event_id={self.event_id}, status={self.status})>"

    def can_retry(self) -> bool:
        """判断任务是否可以重试"""
        return self.retry_count < self.max_retries


class MemoryFeedback(Base):
    """记忆反馈表

    设计原则:
    - 用户标记可疑记忆
    - 管理员复核和处理
    - 形成闭环的复核工作流
    """

    __tablename__ = "memory_feedback"

    # 主键
    id = Column(BigInteger, primary_key=True, autoincrement=True)

    # 关联到结构化记忆
    memory_id = Column(BigInteger, ForeignKey("structured_memories.id"), nullable=False, index=True)

    # 反馈类型: incorrect, outdated, conflict, correct
    feedback_type = Column(String(32), nullable=False, index=True)

    # 反馈内容
    comment = Column(Text, nullable=True)

    # 报告者
    reporter = Column(String(128), nullable=True)

    # 处理状态: pending, reviewed, resolved
    status = Column(String(32), nullable=False, default="pending", index=True)

    # 处理备注
    resolution_note = Column(Text, nullable=True)

    # 处理者
    resolved_by = Column(String(128), nullable=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    # 关联到记忆
    memory = relationship("StructuredMemory", backref="feedbacks")

    # 索引定义
    __table_args__ = (
        Index("idx_feedback_memory", "memory_id"),
        Index("idx_feedback_status_created", "status", "created_at", postgresql_using="btree"),
    )

    def __repr__(self) -> str:
        return f"<MemoryFeedback(id={self.id}, memory_id={self.memory_id}, type={self.feedback_type}, status={self.status})>"


