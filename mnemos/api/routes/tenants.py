"""租户管理接口 - /api/v1/tenants, /api/v1/users

运营后台的核心管理能力: 租户 = 接入 Mnemos 的系统实体, 由运营方
在此开通/禁用, 分配接入密钥。用户维度仅供运营方"查看筛选", 不在
此提供新建 (用户由接入方运行时透传, 见 mnemos/core/chat)。

- POST /tenants          新建租户 (生成 api_key)
- GET  /tenants          列出所有租户 (含 user_count/记忆数/失效率/最近活跃)
- GET  /tenants/{id}     租户详情
- PUT  /tenants/{id}     更新状态 (启用/禁用) / 名称 / 描述
- GET  /users            列出某租户下所有用户 (运营查看筛选用, 非新建)
"""

from datetime import datetime
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from mnemos.api.dependencies import (
    assert_tenant_access,
    get_authenticated_tenant,
    get_db_session,
    require_admin,
)
from mnemos.storage.models import RequestMetric, StructuredMemory, Tenant
from mnemos.storage.repositories.tenants import TenantRepository

router = APIRouter()


# ===== Models =====


class CreateTenantRequest(BaseModel):
    """新建租户请求"""

    tenant_id: str = Field(
        ..., min_length=1, max_length=128, description="业务标识 (全局唯一, 建议英文小写)"
    )
    name: str = Field(..., min_length=1, max_length=256, description="展示名称")
    description: Optional[str] = Field(None, description="描述 (可选)")


class UpdateTenantRequest(BaseModel):
    """更新租户请求"""

    status: Optional[Literal["active", "disabled"]] = Field(None, description="状态")
    name: Optional[str] = Field(None, min_length=1, max_length=256)
    description: Optional[str] = Field(None)


class TenantDetail(BaseModel):
    """租户详情 (含 api_key, 仅新建/详情接口返回)"""

    id: int
    tenant_id: str
    name: str
    api_key: str
    description: Optional[str] = None
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class TenantOverview(BaseModel):
    """租户列表项 (含用户/记忆概况, 不返回 api_key)"""

    id: int
    tenant_id: str
    name: str
    description: Optional[str] = None
    status: str
    created_at: datetime
    user_count: int = 0
    memory_count: int = 0
    invalid_count: int = 0
    last_active: Optional[datetime] = None


class UserItem(BaseModel):
    """租户下的用户 (运营查看筛选用)"""

    user_id: str
    memory_count: int


class TenantDirectoryItem(BaseModel):
    """Minimal non-sensitive metadata used by the connection dialog."""

    tenant_id: str
    name: str


# ===== Helpers =====


async def _tenant_overview_stats(db: AsyncSession, tenant_id: str) -> dict:
    """聚合某租户的 user_count/memory_count/invalid_count/last_active"""
    user_count = (
        await db.execute(
            select(func.count(func.distinct(StructuredMemory.user_id))).where(
                StructuredMemory.tenant_id == tenant_id
            )
        )
    ).scalar_one()
    memory_count = (
        await db.execute(
            select(func.count())
            .select_from(StructuredMemory)
            .where(StructuredMemory.tenant_id == tenant_id)
        )
    ).scalar_one()
    invalid_count = (
        await db.execute(
            select(func.count())
            .select_from(StructuredMemory)
            .where(
                StructuredMemory.tenant_id == tenant_id,
                StructuredMemory.valid_to.isnot(None),
            )
        )
    ).scalar_one()
    last_active = (
        await db.execute(
            select(func.max(RequestMetric.created_at)).where(
                RequestMetric.tenant_id == tenant_id,
                RequestMetric.status_code >= 200,
                RequestMetric.status_code < 400,
            )
        )
    ).scalar_one()
    return {
        "user_count": user_count,
        "memory_count": memory_count,
        "invalid_count": invalid_count,
        "last_active": last_active,
    }


# ===== Endpoints =====


@router.post("/tenants", response_model=TenantDetail, status_code=201, tags=["Tenants"])
async def create_tenant(
    request: CreateTenantRequest,
    db: AsyncSession = Depends(get_db_session),
    _admin: str = Depends(require_admin),
) -> TenantDetail:
    """新建租户 (开通新系统接入), 自动生成接入密钥"""
    repo = TenantRepository(db)
    existing = await repo.get_by_tenant_id_async(request.tenant_id)
    if existing is not None:
        raise HTTPException(status_code=409, detail="tenant_id 已存在")

    tenant = await repo.create_async(
        tenant_id=request.tenant_id,
        name=request.name,
        description=request.description,
    )
    return TenantDetail.model_validate(tenant)


@router.get("/tenants", response_model=List[TenantOverview], tags=["Tenants"])
async def list_tenants(
    db: AsyncSession = Depends(get_db_session),
    _admin: str = Depends(require_admin),
) -> List[TenantOverview]:
    """列出所有租户及其概况 (运营后台首页)"""
    repo = TenantRepository(db)
    tenants = await repo.list_async()

    items: List[TenantOverview] = []
    for t in tenants:
        stats = await _tenant_overview_stats(db, t.tenant_id)
        items.append(
            TenantOverview(
                id=t.id,
                tenant_id=t.tenant_id,
                name=t.name,
                description=t.description,
                status=t.status,
                created_at=t.created_at,
                **stats,
            )
        )
    return items


@router.get("/tenants/{tenant_id}", response_model=TenantDetail, tags=["Tenants"])
async def get_tenant(
    tenant_id: str,
    db: AsyncSession = Depends(get_db_session),
    _admin: str = Depends(require_admin),
) -> TenantDetail:
    """租户详情 (含 api_key)"""
    repo = TenantRepository(db)
    tenant = await repo.get_by_tenant_id_async(tenant_id)
    if tenant is None:
        raise HTTPException(status_code=404, detail="租户不存在")
    return TenantDetail.model_validate(tenant)


@router.put("/tenants/{tenant_id}", response_model=TenantDetail, tags=["Tenants"])
async def update_tenant(
    tenant_id: str,
    request: UpdateTenantRequest,
    db: AsyncSession = Depends(get_db_session),
    _admin: str = Depends(require_admin),
) -> TenantDetail:
    """更新租户 (启用/禁用/改名/改描述)"""
    repo = TenantRepository(db)
    tenant = await repo.get_by_tenant_id_async(tenant_id)
    if tenant is None:
        raise HTTPException(status_code=404, detail="租户不存在")

    if request.status is not None:
        tenant = await repo.update_status_async(tenant_id, request.status)
    if request.name is not None:
        tenant.name = request.name
    if request.description is not None:
        tenant.description = request.description
    await db.flush()
    await db.refresh(tenant)
    return TenantDetail.model_validate(tenant)


@router.get("/users", response_model=List[UserItem], tags=["Tenants"])
async def list_users(
    tenant_id: str = Query(..., description="租户 ID"),
    db: AsyncSession = Depends(get_db_session),
    _admin: str = Depends(require_admin),
) -> List[UserItem]:
    """列出某租户下所有用户及其记忆数 (运营查看筛选, 非新建)"""
    stmt = (
        select(StructuredMemory.user_id, func.count())
        .where(StructuredMemory.tenant_id == tenant_id)
        .group_by(StructuredMemory.user_id)
        .order_by(func.count().desc())
    )
    rows = (await db.execute(stmt)).all()
    return [UserItem(user_id=row[0], memory_count=row[1]) for row in rows]


@router.get(
    "/connection/tenants",
    response_model=List[TenantDirectoryItem],
    tags=["Connection"],
)
async def list_connection_tenants(
    db: AsyncSession = Depends(get_db_session),
) -> List[TenantDirectoryItem]:
    """Return only active tenant IDs/names; never expose users or statistics."""
    rows = (
        await db.execute(
            select(Tenant)
            .where(Tenant.status == "active")
            .order_by(Tenant.name.asc())
        )
    ).scalars().all()
    return [TenantDirectoryItem(tenant_id=item.tenant_id, name=item.name) for item in rows]


@router.get(
    "/connection/users",
    response_model=List[UserItem],
    tags=["Connection"],
)
async def list_connection_users(
    tenant_id: str = Query(..., description="租户 ID"),
    db: AsyncSession = Depends(get_db_session),
    tenant: Optional[Tenant] = Depends(get_authenticated_tenant),
) -> List[UserItem]:
    """List users only after a valid key proves access to that tenant."""
    assert_tenant_access(tenant_id, tenant)
    stmt = (
        select(StructuredMemory.user_id, func.count())
        .where(StructuredMemory.tenant_id == tenant_id)
        .group_by(StructuredMemory.user_id)
        .order_by(func.count().desc())
    )
    rows = (await db.execute(stmt)).all()
    return [UserItem(user_id=row[0], memory_count=row[1]) for row in rows]

