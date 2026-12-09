"""create operations monitoring tables

Revision ID: 20260721_0004
Revises: 20260721_0003
Create Date: 2026-07-21 17:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20260721_0004"
down_revision: Union[str, None] = "20260721_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create runtime request metrics and operations alert history."""
    op.create_table(
        "request_metrics",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=True),
        sa.Column("method", sa.String(length=8), nullable=False),
        sa.Column("path", sa.String(length=255), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_request_metrics_tenant_id", "request_metrics", ["tenant_id"])
    op.create_index("ix_request_metrics_created_at", "request_metrics", ["created_at"])
    op.create_index("idx_request_metrics_tenant_created", "request_metrics", ["tenant_id", "created_at"])
    op.create_index("idx_request_metrics_created", "request_metrics", ["created_at"])

    op.create_table(
        "operation_alerts",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("alert_type", sa.String(length=64), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=True),
        sa.Column("request_metric_id", sa.BigInteger(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["request_metric_id"], ["request_metrics.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_operation_alerts_severity", "operation_alerts", ["severity"])
    op.create_index("ix_operation_alerts_alert_type", "operation_alerts", ["alert_type"])
    op.create_index("ix_operation_alerts_tenant_id", "operation_alerts", ["tenant_id"])
    op.create_index("ix_operation_alerts_request_metric_id", "operation_alerts", ["request_metric_id"])
    op.create_index("ix_operation_alerts_created_at", "operation_alerts", ["created_at"])
    op.create_index("idx_operation_alerts_created", "operation_alerts", ["created_at"])
    op.create_index("idx_operation_alerts_severity_created", "operation_alerts", ["severity", "created_at"])


def downgrade() -> None:
    """Drop runtime request metrics and operations alert history."""
    op.drop_table("operation_alerts")
    op.drop_table("request_metrics")

