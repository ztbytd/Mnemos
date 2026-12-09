"""Alembic 迁移环境配置"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# 导入配置和模型
from mnemos.config.settings import settings
from mnemos.storage.database import Base
from mnemos.storage import models  # noqa: F401 - register all ORM models

# Alembic Config 对象
config = context.config

# 设置日志
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# 设置数据库 URL
config.set_main_option("sqlalchemy.url", settings.database_url_str)

# 元数据对象 (用于自动生成迁移)
# 注意: 需要在这里导入所有 ORM 模型,确保元数据完整
target_metadata = Base.metadata

# 其他配置
# ...


def run_migrations_offline() -> None:
    """
    在 'offline' 模式下运行迁移。

    这会将 URL 配置为只输出 SQL 脚本,而不实际连接数据库。

    使用场景:
    - 生成 SQL 脚本用于手动审查
    - 在无法直接访问数据库的环境中生成迁移脚本
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    在 'online' 模式下运行迁移。

    这会创建 Engine 并连接到数据库,实际执行迁移。

    使用场景:
    - 正常的数据库迁移操作
    - 自动化测试中的数据库初始化
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


# 根据运行模式选择执行方式
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
