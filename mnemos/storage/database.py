"""数据库连接管理"""

from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator, Generator

from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from mnemos.config.settings import settings

# 声明式基类
Base = declarative_base()

# 同步引擎 (用于 Alembic 迁移)
sync_engine = create_engine(
    settings.database_url_str,
    pool_size=settings.database_pool_size,
    pool_timeout=settings.database_pool_timeout,
    pool_recycle=settings.database_pool_recycle,
    echo=settings.debug,
)

# 同步会话工厂
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=sync_engine,
)

# 异步引擎 (用于 FastAPI 异步路由)
# 注意: PostgreSQL 异步驱动需要使用 asyncpg
async_database_url = settings.database_url_str.replace(
    "postgresql://", "postgresql+asyncpg://"
)

async_engine = create_async_engine(
    async_database_url,
    pool_size=settings.database_pool_size,
    pool_timeout=settings.database_pool_timeout,
    pool_recycle=settings.database_pool_recycle,
    echo=settings.debug,
)

# 异步会话工厂
AsyncSessionLocal = async_sessionmaker(
    async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    获取同步数据库会话 (Context Manager)

    用于:
    - Celery 任务
    - 命令行工具
    - 测试

    示例:
        with get_db() as db:
            user = db.query(User).first()
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@asynccontextmanager
async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    """
    获取异步数据库会话 (Async Context Manager)

    用于:
    - FastAPI 路由
    - 异步任务

    示例:
        async with get_async_db() as db:
            result = await db.execute(select(User))
            user = result.scalar_one_or_none()
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def get_db_dependency() -> Generator[Session, None, None]:
    """
    FastAPI 依赖注入 - 同步版本

    示例:
        @app.get("/users")
        def get_users(db: Session = Depends(get_db_dependency)):
            return db.query(User).all()
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def get_async_db_dependency() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI 依赖注入 - 异步版本

    示例:
        @app.get("/users")
        async def get_users(db: AsyncSession = Depends(get_async_db_dependency)):
            result = await db.execute(select(User))
            return result.scalars().all()
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


# 监听连接事件,确保 pgvector 扩展可用
@event.listens_for(sync_engine, "connect")
def receive_connect(dbapi_conn, connection_record):  # type: ignore
    """同步引擎连接时的回调"""
    # 可以在这里执行一些初始化操作
    # 例如: 设置搜索路径、加载扩展等
    pass


@event.listens_for(async_engine.sync_engine, "connect")
def receive_async_connect(dbapi_conn, connection_record):  # type: ignore
    """异步引擎连接时的回调"""
    pass


def init_db() -> None:
    """
    初始化数据库 (创建所有表)

    注意: 生产环境应使用 Alembic 迁移,此函数仅用于开发和测试
    """
    Base.metadata.create_all(bind=sync_engine)


async def init_db_async() -> None:
    """
    异步初始化数据库 (创建所有表)

    注意: 生产环境应使用 Alembic 迁移,此函数仅用于开发和测试
    """
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


def drop_db() -> None:
    """
    删除所有表 (危险操作!)

    注意: 仅用于测试环境
    """
    Base.metadata.drop_all(bind=sync_engine)


async def drop_db_async() -> None:
    """
    异步删除所有表 (危险操作!)

    注意: 仅用于测试环境
    """
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
