"""create governance audit trail

Revision ID: 20260820_0005
Revises: 20260721_0004
Create Date: 2026-08-20 16:00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20260820_0005"
down_revision: Union[str, None] = "20260721_0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "governance_audits",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("memory_id", sa.BigInteger(), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("operator", sa.String(length=128), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("before_state", postgresql.JSONB(), nullable=False),
        sa.Column("after_state", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["memory_id"], ["structured_memories.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_governance_audits_tenant_id", "governance_audits", ["tenant_id"])
    op.create_index("ix_governance_audits_user_id", "governance_audits", ["user_id"])
    op.create_index("ix_governance_audits_memory_id", "governance_audits", ["memory_id"])
    op.create_index("ix_governance_audits_action", "governance_audits", ["action"])
    op.create_index("ix_governance_audits_created_at", "governance_audits", ["created_at"])
    op.create_index(
        "idx_governance_audits_memory_created",
        "governance_audits",
        ["memory_id", "created_at"],
    )
    op.create_index(
        "idx_governance_audits_tenant_created",
        "governance_audits",
        ["tenant_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_table("governance_audits")
