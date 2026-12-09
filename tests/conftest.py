"""Pytest 配置文件"""

import os
from typing import AsyncGenerator, Generator

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from mnemos.storage.database import Base
from mnemos.storage import models  # noqa: F401 - register all ORM models


# 设置测试环境变量
os.environ["TESTING"] = "1"

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://mnemos:mnemos_test@localhost:5432/mnemos_test",
)


@pytest.fixture(scope="session")
def postgresql_available():
    """Probe the dedicated PostgreSQL test database once per test session."""
    database = make_url(TEST_DATABASE_URL).database or ""
    if not database.endswith("_test"):
        pytest.fail(
            f"拒绝在非测试数据库上创建/删除表: {database!r}; 数据库名必须以 _test 结尾"
        )
    engine = create_engine(
        TEST_DATABASE_URL, echo=False, connect_args={"connect_timeout": 2}
    )
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("PostgreSQL 测试库不可用，跳过数据库相关测试")
    finally:
        engine.dispose()
    return True


@pytest.fixture(scope="function")
def db_engine(postgresql_available):
    """Create a fresh schema for one repository or integration test."""
    engine = create_engine(
        TEST_DATABASE_URL, echo=False, connect_args={"connect_timeout": 2}
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture(scope="function")
async def async_db_engine(postgresql_available):
    """Create a fresh schema for an async repository test."""
    async_url = TEST_DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
    engine = create_async_engine(async_url, connect_args={"timeout": 2})
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture(scope="function")
def db_session(db_engine) -> Generator[Session, None, None]:
    factory = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@pytest.fixture(scope="function")
async def async_db_session(async_db_engine) -> AsyncGenerator[AsyncSession, None]:
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@pytest.fixture(scope="function")
def client(db_engine, monkeypatch):
    """Run API requests against the guarded test database using async sessions."""
    from unittest.mock import AsyncMock, Mock

    from fastapi.testclient import TestClient
    from sqlalchemy.pool import NullPool

    import mnemos.api.main as main_module
    import mnemos.core.retrieval.retrievers.semantic as semantic_module
    from mnemos.core.retrieval.intent import IntentClassifier, QueryInterpretation, QueryIntent, TemporalFocus
    from mnemos.api.dependencies import get_async_session
    from mnemos.config.settings import settings

    if make_url(settings.database_url_str) != make_url(TEST_DATABASE_URL):
        pytest.fail("API 测试的 DATABASE_URL 必须与 TEST_DATABASE_URL 一致")

    async_url = TEST_DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
    engine = create_async_engine(async_url, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    embedding_service = Mock()
    embedding_service.generate_embedding.return_value = [0.1] * 3072
    embedding_service.generate_embedding_async = AsyncMock(return_value=[0.1] * 3072)
    monkeypatch.setattr(semantic_module, "get_embedding_service", lambda: embedding_service)
    # These API tests cover HTTP/schema/storage behavior. Supply an explicit
    # semantic model result instead of silently contacting a paid intent model.
    interpretation = QueryInterpretation(QueryIntent.TASK, .9, TemporalFocus.UNKNOWN,
                                          ("api-fixture-relation",), "API fixture's recorded fact")
    monkeypatch.setattr(IntentClassifier, "classify_detailed", Mock(return_value=interpretation))
    monkeypatch.setattr(IntentClassifier, "classify_detailed_async", AsyncMock(return_value=interpretation))

    async def override_get_async_session():
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    previous_override = main_module.app.dependency_overrides.get(get_async_session)
    main_module.app.dependency_overrides[get_async_session] = override_get_async_session
    monkeypatch.setattr(main_module, "AsyncSessionLocal", factory)
    try:
        with TestClient(main_module.app) as test_client:
            yield test_client
    finally:
        if previous_override is None:
            main_module.app.dependency_overrides.pop(get_async_session, None)
        else:
            main_module.app.dependency_overrides[get_async_session] = previous_override
        import asyncio

        asyncio.run(engine.dispose())


@pytest.fixture(scope="module")
def migrated_db_engine(postgresql_available):
    """Apply real Alembic migrations for schema-contract integration tests."""
    from pathlib import Path

    from alembic import command
    from alembic.config import Config

    from mnemos.config.settings import settings

    if make_url(settings.database_url_str) != make_url(TEST_DATABASE_URL):
        pytest.fail("迁移测试的 DATABASE_URL 必须与 TEST_DATABASE_URL 一致")

    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    engine = create_engine(TEST_DATABASE_URL, connect_args={"connect_timeout": 2})
    # Repository fixtures manage tables through metadata, so their cleanup can
    # leave an Alembic stamp without the corresponding schema. Reset both in
    # this dedicated, suffix-guarded test database before testing migrations.
    Base.metadata.drop_all(bind=engine)
    command.stamp(config, "base", purge=True)
    try:
        command.upgrade(config, "head")
        yield engine
    finally:
        try:
            # Keep pgvector available for following repository tests.
            command.downgrade(config, "20260707_0000_initial")
        finally:
            engine.dispose()


@pytest.fixture(scope="session")
def test_settings():
    """测试环境配置"""
    from mnemos.config.settings import Settings

    return Settings(
        database_url="postgresql://mnemos:mnemos_test@localhost:5432/mnemos_test",
        redis_url="redis://localhost:6379/15",
        debug=True,
        log_level="DEBUG",
    )


@pytest.fixture
def sample_event_data():
    """示例事件数据"""
    return {
        "tenant_id": "test-tenant",
        "user_id": "test-user",
        "event_type": "message",
        "content": {
            "role": "user",
            "text": "我喜欢喝拿铁",
        },
    }
