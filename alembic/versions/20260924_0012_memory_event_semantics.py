"""Keep event timing separate from the validity of a remembered claim.

Revision ID: 20260924_0012
Revises: 20260923_0011
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20260924_0012"
down_revision: str | None = "20260923_0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "structured_memories", "fact_time_scope",
        existing_type=sa.String(length=16), nullable=True, server_default=None,
    )
    op.add_column("structured_memories", sa.Column("assertion_status", sa.String(16)))
    op.add_column("structured_memories", sa.Column("event_time_from", sa.DateTime(timezone=True)))
    op.add_column("structured_memories", sa.Column("event_time_to", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.drop_column("structured_memories", "event_time_to")
    op.drop_column("structured_memories", "event_time_from")
    op.drop_column("structured_memories", "assertion_status")
    op.execute("UPDATE structured_memories SET fact_time_scope = 'unknown' WHERE fact_time_scope IS NULL")
    op.alter_column(
        "structured_memories", "fact_time_scope",
        existing_type=sa.String(length=16), nullable=False, server_default="unknown",
    )
