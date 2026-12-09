"""TenantRepository - 租户存储层

提供租户的 CRUD 操作:
- 新建租户 (自动生成 api_key)
- 按 tenant_id / api_key 查询
- 列出所有租户
- 更新状态 (启用/禁用)
"""

import secrets
from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import Tenant


def generate_api_key() -> str:
    """生成接入密钥 (mnk_ 前缀 + 32 位随机十六进制)"""
    return f"mnk_{secrets.token_hex(16)}"


class TenantRepository:
    """租户存储 Repository"""

    def __init__(self, session: Session | AsyncSession):
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    async def create_async(
        self,
        tenant_id: str,
        name: str,
        description: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Tenant:
        """异步创建租户

        Args:
            tenant_id: 业务标识 (全局唯一)
            name: 展示名称
            description: 描述 (可选)
            api_key: 接入密钥 (可选, 默认自动生成)

        Returns:
            Tenant: 创建的租户对象
        """
        tenant = Tenant(
            tenant_id=tenant_id,
            name=name,
            description=description,
            api_key=api_key or generate_api_key(),
            status="active",
        )
        session = self.session  # type: ignore
        session.add(tenant)
        await session.flush()
        await session.refresh(tenant)
        return tenant

    async def get_by_tenant_id_async(self, tenant_id: str) -> Optional[Tenant]:
        """异步按 tenant_id 查询"""
        session = self.session  # type: ignore
        stmt = select(Tenant).where(Tenant.tenant_id == tenant_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_api_key_async(self, api_key: str) -> Optional[Tenant]:
        """异步按接入密钥查询租户。"""
        session = self.session  # type: ignore
        stmt = select(Tenant).where(Tenant.api_key == api_key)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id_async(self, id: int) -> Optional[Tenant]:
        """异步按主键查询"""
        session = self.session  # type: ignore
        stmt = select(Tenant).where(Tenant.id == id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_async(self) -> List[Tenant]:
        """异步列出所有租户 (按创建时间倒序)"""
        session = self.session  # type: ignore
        stmt = select(Tenant).order_by(Tenant.created_at.desc())
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def update_status_async(
        self, tenant_id: str, status: str
    ) -> Optional[Tenant]:
        """异步更新租户状态 (active/disabled)"""
        tenant = await self.get_by_tenant_id_async(tenant_id)
        if tenant is None:
            return None
        tenant.status = status
        tenant.updated_at = datetime.utcnow()
        session = self.session  # type: ignore
        await session.flush()
        return tenant
