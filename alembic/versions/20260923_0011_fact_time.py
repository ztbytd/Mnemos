"""Separate fact time from memory record lifecycle.

Revision ID: 20260923_0011
Revises: 20260914_0010
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20260923_0011"
down_revision: str | None = "20260914_0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "structured_memories",
        sa.Column(
            "fact_time_scope",
            sa.String(length=16),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.add_column(
        "structured_memories",
        sa.Column("fact_valid_from", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "structured_memories",
        sa.Column("fact_valid_to", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "idx_structured_fact_time_scope", "structured_memories", ["fact_time_scope"]
    )


def downgrade() -> None:
    op.drop_index("idx_structured_fact_time_scope", table_name="structured_memories")
    op.drop_column("structured_memories", "fact_valid_to")
    op.drop_column("structured_memories", "fact_valid_from")
    op.drop_column("structured_memories", "fact_time_scope")
