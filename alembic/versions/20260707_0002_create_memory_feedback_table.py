"""create memory_feedback table

Revision ID: 20260707_0002
Revises: 20260707_0001_create_core_tables
Create Date: 2026-07-07 16:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '20260707_0002'
down_revision: Union[str, None] = '20260707_0001_create_core_tables'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """创建 memory_feedback 表"""
    op.create_table(
        'memory_feedback',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('memory_id', sa.BigInteger(), nullable=False),
        sa.Column('feedback_type', sa.String(length=32), nullable=False),
        sa.Column('comment', sa.Text(), nullable=True),
        sa.Column('reporter', sa.String(length=128), nullable=True),
        sa.Column('status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('resolution_note', sa.Text(), nullable=True),
        sa.Column('resolved_by', sa.String(length=128), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('now()')),
        sa.Column('resolved_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['memory_id'], ['structured_memories.id'], ),
        sa.PrimaryKeyConstraint('id')
    )

    # 创建索引
    op.create_index('idx_feedback_memory', 'memory_feedback', ['memory_id'], unique=False)
    op.create_index('idx_feedback_status_created', 'memory_feedback', ['status', 'created_at'], unique=False)


def downgrade() -> None:
    """删除 memory_feedback 表"""
    op.drop_index('idx_feedback_status_created', table_name='memory_feedback')
    op.drop_index('idx_feedback_memory', table_name='memory_feedback')
    op.drop_table('memory_feedback')
