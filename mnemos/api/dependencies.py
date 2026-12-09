"""API 依赖注入

提供常用的依赖注入函数:
- 数据库会话
- 服务实例
"""

from hmac import compare_digest
from typing import Annotated, AsyncGenerator, Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.config.settings import settings
from mnemos.storage.database import AsyncSessionLocal
from mnemos.storage.models import Tenant
from mnemos.storage.repositories.tenants import TenantRepository
from mnemos.core.ingestion.service import IngestionService
from mnemos.core.retrieval.service import RecallService


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """获取异步数据库会话

    Yields:
        AsyncSession: 数据库会话
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# 别名: admin 路由使用 get_db_session 命名,指向同一异步会话依赖
get_db_session = get_async_session


async def get_authenticated_tenant(
    session: Annotated[AsyncSession, Depends(get_async_session)],
    x_api_key: Annotated[Optional[str], Header(alias="X-API-Key")] = None,
) -> Optional[Tenant]:
    """Authenticate an integration and return the tenant bound to its key."""
    if settings.testing or not settings.auth_enabled:
        return None
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 X-API-Key 接入凭证",
        )
    tenant = await TenantRepository(session).get_by_api_key_async(x_api_key)
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的 X-API-Key 接入凭证",
        )
    if tenant.status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="租户已被禁用",
        )
    return tenant


def assert_tenant_access(requested_tenant_id: str, tenant: Optional[Tenant]) -> None:
    """Reject attempts to use a valid key for a different tenant."""
    if tenant is not None and tenant.tenant_id != requested_tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="接入凭证与 tenant_id 不匹配",
        )


async def require_admin(
    x_admin_key: Annotated[Optional[str], Header(alias="X-Admin-Key")] = None,
) -> str:
    """Protect governance and operations endpoints with an admin key."""
    if settings.testing or not settings.auth_enabled:
        return "test-admin"
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="服务端尚未配置 ADMIN_API_KEY",
        )
    if not x_admin_key or not compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的 X-Admin-Key 管理凭证",
        )
    return "admin"


async def get_ingestion_service(
    session: AsyncSession,
) -> IngestionService:
    """获取写入服务实例

    Args:
        session: 数据库会话

    Returns:
        IngestionService: 写入服务实例
    """
    return IngestionService(session)


async def get_recall_service(
    session: AsyncSession,
) -> RecallService:
    """获取召回服务实例

    Args:
        session: 数据库会话

    Returns:
        RecallService: 召回服务实例
    """
    return RecallService(session)
