"""replace memory-space categories with agent scope

Revision ID: 20260914_0009
Revises: 20260914_0008
Create Date: 2026-09-14 22:00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260914_0009"
down_revision: Union[str, None] = "20260914_0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _upgrade_table(table_name: str, old_index: str, new_index: str) -> None:
    op.drop_index(old_index, table_name=table_name)
    op.alter_column(
        table_name,
        "memory_space",
        new_column_name="agent_id",
        existing_type=sa.String(length=128),
        existing_nullable=False,
        server_default=sa.text("'default'"),
    )
    op.execute(
        sa.text(
            f"UPDATE {table_name} "
            "SET agent_id = CASE "
            "WHEN agent_id = 'personal' THEN 'default' "
            "ELSE replace(agent_id, ':', '-') END"
        )
    )
    op.create_index(
        new_index,
        table_name,
        ["tenant_id", "user_id", "agent_id"],
    )


def upgrade() -> None:
    _upgrade_table(
        "raw_events",
        "idx_raw_events_memory_space",
        "idx_raw_events_agent",
    )
    _upgrade_table(
        "structured_memories",
        "idx_structured_memory_space",
        "idx_structured_agent",
    )


def _downgrade_table(table_name: str, new_index: str, old_index: str) -> None:
    op.drop_index(new_index, table_name=table_name)
    op.alter_column(
        table_name,
        "agent_id",
        new_column_name="memory_space",
        existing_type=sa.String(length=128),
        existing_nullable=False,
        server_default=sa.text("'personal'"),
    )
    op.create_index(
        old_index,
        table_name,
        ["tenant_id", "user_id", "memory_space"],
    )


def downgrade() -> None:
    _downgrade_table(
        "structured_memories",
        "idx_structured_agent",
        "idx_structured_memory_space",
    )
    _downgrade_table(
        "raw_events",
        "idx_raw_events_agent",
        "idx_raw_events_memory_space",
    )
