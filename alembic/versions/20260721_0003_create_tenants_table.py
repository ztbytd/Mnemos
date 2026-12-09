"""create tenants table

Revision ID: 20260721_0003
Revises: 20260707_0002
Create Date: 2026-07-21 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '20260721_0003'
down_revision: Union[str, None] = '20260707_0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """创建 tenants 表"""
    op.create_table(
        'tenants',
        sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column('tenant_id', sa.String(length=128), nullable=False),
        sa.Column('name', sa.String(length=256), nullable=False),
        sa.Column('api_key', sa.String(length=128), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('status', sa.String(length=32), nullable=False, server_default='active'),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('now()')),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('now()')),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('tenant_id'),
        sa.UniqueConstraint('api_key'),
    )

    # 创建索引
    op.create_index('idx_tenants_tenant_id', 'tenants', ['tenant_id'], unique=True)
    op.create_index('idx_tenants_api_key', 'tenants', ['api_key'], unique=True)
    op.create_index('idx_tenants_status', 'tenants', ['status'], unique=False)


def downgrade() -> None:
    """删除 tenants 表"""
    op.drop_index('idx_tenants_status', table_name='tenants')
    op.drop_index('idx_tenants_api_key', table_name='tenants')
    op.drop_index('idx_tenants_tenant_id', table_name='tenants')
    op.drop_table('tenants')
