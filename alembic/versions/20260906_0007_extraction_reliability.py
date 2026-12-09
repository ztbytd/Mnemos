"""add extraction dispatch recovery metadata

Revision ID: 20260906_0007
Revises: 20260820_0006
Create Date: 2026-09-06 15:00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260906_0007"
down_revision: Union[str, None] = "20260820_0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "extraction_queue",
        sa.Column("last_dispatched_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "extraction_queue",
        sa.Column("dispatch_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.create_index(
        "ix_extraction_queue_last_dispatched_at",
        "extraction_queue",
        ["last_dispatched_at"],
    )
    op.create_index(
        "idx_extraction_recovery",
        "extraction_queue",
        ["status", "last_dispatched_at", "created_at"],
    )
    op.create_index(
        "uq_extraction_active_event",
        "extraction_queue",
        ["event_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('pending', 'processing')"),
    )


def downgrade() -> None:
    op.drop_index("uq_extraction_active_event", table_name="extraction_queue")
    op.drop_index("idx_extraction_recovery", table_name="extraction_queue")
    op.drop_index("ix_extraction_queue_last_dispatched_at", table_name="extraction_queue")
    op.drop_column("extraction_queue", "dispatch_count")
    op.drop_column("extraction_queue", "last_dispatched_at")
