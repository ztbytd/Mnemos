"""Initial migration - Database setup

Revision ID: 20260707_0000_initial
Revises:
Create Date: 2026-07-07 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '20260707_0000_initial'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """迁移升级操作"""
    # 启用 pgvector 扩展
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')


def downgrade() -> None:
    """迁移回滚操作"""
    # 删除 pgvector 扩展
    op.execute('DROP EXTENSION IF EXISTS vector')
