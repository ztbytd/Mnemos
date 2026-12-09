"""Create core tables

Revision ID: 20260707_0001_create_core_tables
Revises: 20260707_0000_initial
Create Date: 2026-07-07 12:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision: str = '20260707_0001_create_core_tables'
down_revision: Union[str, None] = '20260707_0000_initial'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """创建核心表"""

    # 1. 创建 raw_events 表 (L0 原样层)
    op.create_table(
        'raw_events',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('event_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tenant_id', sa.String(length=128), nullable=False),
        sa.Column('user_id', sa.String(length=128), nullable=False),
        sa.Column('session_id', sa.String(length=128), nullable=True),
        sa.Column('event_type', sa.String(length=32), nullable=False),
        sa.Column('content', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('event_id')
    )

    # raw_events 索引
    op.create_index('idx_raw_events_event_id', 'raw_events', ['event_id'], unique=False)
    op.create_index('idx_raw_events_tenant_id', 'raw_events', ['tenant_id'], unique=False)
    op.create_index('idx_raw_events_user_id', 'raw_events', ['user_id'], unique=False)
    op.create_index('idx_raw_events_tenant_user', 'raw_events', ['tenant_id', 'user_id'], unique=False)
    op.create_index('idx_raw_events_created', 'raw_events', ['created_at'], unique=False)

    # 2. 创建 structured_memories 表 (L1 结构化层)
    op.create_table(
        'structured_memories',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('memory_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tenant_id', sa.String(length=128), nullable=False),
        sa.Column('user_id', sa.String(length=128), nullable=False),
        sa.Column('memory_type', sa.String(length=32), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('structured_data', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('valid_from', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('valid_to', sa.DateTime(timezone=True), nullable=True),
        sa.Column('supersedes_id', sa.BigInteger(), nullable=True),
        sa.Column('superseded_by_id', sa.BigInteger(), nullable=True),
        sa.Column('source_event_ids', postgresql.ARRAY(postgresql.UUID(as_uuid=True)), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False, server_default='0.8'),
        sa.Column('recall_weight', sa.Float(), nullable=False, server_default='1.0'),
        sa.Column('recall_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('last_recalled_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['supersedes_id'], ['structured_memories.id'], ),
        sa.ForeignKeyConstraint(['superseded_by_id'], ['structured_memories.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('memory_id')
    )

    # structured_memories 索引
    op.create_index('idx_structured_memory_id', 'structured_memories', ['memory_id'], unique=False)
    op.create_index('idx_structured_tenant_id', 'structured_memories', ['tenant_id'], unique=False)
    op.create_index('idx_structured_user_id', 'structured_memories', ['user_id'], unique=False)
    op.create_index('idx_structured_tenant_user', 'structured_memories', ['tenant_id', 'user_id'], unique=False)
    op.create_index('idx_structured_valid_from', 'structured_memories', ['valid_from'], unique=False)
    op.create_index('idx_structured_valid_to', 'structured_memories', ['valid_to'], unique=False)
    op.create_index('idx_structured_valid', 'structured_memories', ['valid_from', 'valid_to'], unique=False)
    op.create_index('idx_structured_type', 'structured_memories', ['memory_type'], unique=False)
    op.create_index('idx_structured_confidence', 'structured_memories', ['confidence'], unique=False)

    # 优化有效记忆查询的部分索引
    op.create_index(
        'idx_structured_tenant_user_valid',
        'structured_memories',
        ['tenant_id', 'user_id', 'valid_from', 'valid_to'],
        unique=False,
        postgresql_where=sa.text('valid_to IS NULL')
    )

    # 3. 创建 vector_memories 表 (L2 向量层)
    op.create_table(
        'vector_memories',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('memory_id', sa.BigInteger(), nullable=False),
        sa.Column('tenant_id', sa.String(length=128), nullable=False),
        sa.Column('user_id', sa.String(length=128), nullable=False),
        sa.Column('embedding', Vector(3072), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['memory_id'], ['structured_memories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )

    # vector_memories 索引
    op.create_index('idx_vector_memory_id', 'vector_memories', ['memory_id'], unique=False)
    op.create_index('idx_vector_tenant_user', 'vector_memories', ['tenant_id', 'user_id'], unique=False)

    # 保留完整 3072 维 vector；HNSW 使用支持至 4000 维的 halfvec
    # 表达式索引。最终排序由应用层使用原始向量精确重排。
    op.execute(
        """
        CREATE INDEX idx_vector_embedding
        ON vector_memories
        USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )

    # 4. 创建 extraction_queue 表 (异步抽取队列)
    op.create_table(
        'extraction_queue',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('event_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tenant_id', sa.String(length=128), nullable=False),
        sa.Column('user_id', sa.String(length=128), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('priority', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('retry_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('max_retries', sa.Integer(), nullable=False, server_default='3'),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )

    # extraction_queue 索引
    op.create_index('idx_extraction_event_id', 'extraction_queue', ['event_id'], unique=False)
    op.create_index('idx_extraction_user_id', 'extraction_queue', ['user_id'], unique=False)
    op.create_index('idx_extraction_status', 'extraction_queue', ['status'], unique=False)
    op.create_index('idx_extraction_priority', 'extraction_queue', ['priority'], unique=False)
    op.create_index('idx_extraction_created', 'extraction_queue', ['created_at'], unique=False)
    op.create_index(
        'idx_extraction_status_priority',
        'extraction_queue',
        ['status', 'priority', 'created_at'],
        unique=False
    )
    op.create_index('idx_extraction_user', 'extraction_queue', ['user_id', 'created_at'], unique=False)


def downgrade() -> None:
    """删除核心表"""
    op.drop_table('extraction_queue')
    op.drop_table('vector_memories')
    op.drop_table('structured_memories')
    op.drop_table('raw_events')
