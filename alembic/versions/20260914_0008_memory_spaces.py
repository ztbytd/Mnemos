"""add isolated memory spaces

Revision ID: 20260914_0008
Revises: 20260906_0007
Create Date: 2026-09-14 18:00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260914_0008"
down_revision: Union[str, None] = "20260906_0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "raw_events",
        sa.Column("memory_space", sa.String(length=128), server_default="personal", nullable=False),
    )
    op.add_column(
        "structured_memories",
        sa.Column("memory_space", sa.String(length=128), server_default="personal", nullable=False),
    )
    op.create_index(
        "idx_raw_events_memory_space",
        "raw_events",
        ["tenant_id", "user_id", "memory_space"],
    )
    op.create_index(
        "idx_structured_memory_space",
        "structured_memories",
        ["tenant_id", "user_id", "memory_space"],
    )


def downgrade() -> None:
    op.drop_index("idx_structured_memory_space", table_name="structured_memories")
    op.drop_index("idx_raw_events_memory_space", table_name="raw_events")
    op.drop_column("structured_memories", "memory_space")
    op.drop_column("raw_events", "memory_space")
