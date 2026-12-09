"""add route-aware and extraction-stage performance metrics

Revision ID: 20260914_0010
Revises: 20260914_0009
Create Date: 2026-09-14 23:30:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260914_0010"
down_revision: Union[str, None] = "20260914_0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "request_metrics",
        sa.Column(
            "route_class",
            sa.String(length=32),
            nullable=False,
            server_default="ordinary",
        ),
    )
    op.add_column(
        "request_metrics", sa.Column("warning_threshold_ms", sa.Float(), nullable=True)
    )
    op.add_column(
        "request_metrics", sa.Column("critical_threshold_ms", sa.Float(), nullable=True)
    )
    op.add_column("request_metrics", sa.Column("recall_ms", sa.Float(), nullable=True))
    op.add_column("request_metrics", sa.Column("chat_llm_ms", sa.Float(), nullable=True))
    op.add_column("request_metrics", sa.Column("ttft_ms", sa.Float(), nullable=True))
    op.add_column("request_metrics", sa.Column("l0_write_ms", sa.Float(), nullable=True))
    op.add_column("request_metrics", sa.Column("embedding_ms", sa.Float(), nullable=True))
    op.add_column(
        "request_metrics",
        sa.Column(
            "embedding_request_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column(
        "request_metrics",
        sa.Column(
            "embedding_text_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )

    op.add_column("extraction_queue", sa.Column("queue_wait_ms", sa.Float(), nullable=True))
    op.add_column("extraction_queue", sa.Column("processing_ms", sa.Float(), nullable=True))
    op.add_column(
        "extraction_queue", sa.Column("extraction_llm_ms", sa.Float(), nullable=True)
    )
    op.add_column(
        "extraction_queue", sa.Column("conflict_detection_ms", sa.Float(), nullable=True)
    )
    op.add_column("extraction_queue", sa.Column("embedding_ms", sa.Float(), nullable=True))
    op.add_column(
        "extraction_queue",
        sa.Column(
            "embedding_request_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.add_column(
        "extraction_queue",
        sa.Column(
            "embedding_text_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )


def downgrade() -> None:
    op.drop_column("extraction_queue", "embedding_text_count")
    op.drop_column("extraction_queue", "embedding_request_count")
    op.drop_column("extraction_queue", "embedding_ms")
    op.drop_column("extraction_queue", "conflict_detection_ms")
    op.drop_column("extraction_queue", "extraction_llm_ms")
    op.drop_column("extraction_queue", "processing_ms")
    op.drop_column("extraction_queue", "queue_wait_ms")

    op.drop_column("request_metrics", "embedding_text_count")
    op.drop_column("request_metrics", "embedding_request_count")
    op.drop_column("request_metrics", "embedding_ms")
    op.drop_column("request_metrics", "l0_write_ms")
    op.drop_column("request_metrics", "ttft_ms")
    op.drop_column("request_metrics", "chat_llm_ms")
    op.drop_column("request_metrics", "recall_ms")
    op.drop_column("request_metrics", "critical_threshold_ms")
    op.drop_column("request_metrics", "warning_threshold_ms")
    op.drop_column("request_metrics", "route_class")
