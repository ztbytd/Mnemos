"""config 命令 - 配置管理"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import click

from mnemos.cli.utils import (
    echo_error,
    echo_success,
    echo_warning,
    echo_info,
    format_json,
)


# 配置文件路径
CONFIG_DIR = Path.home() / ".mnemos"
CONFIG_FILE = CONFIG_DIR / "config.json"


def load_config() -> Dict[str, Any]:
    """加载配置文件"""
    if not CONFIG_FILE.exists():
        return {}

    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        echo_warning(f"无法读取配置文件: {e}")
        return {}


def save_config(config: Dict[str, Any]) -> None:
    """保存配置文件"""
    # 确保目录存在
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        echo_error(f"无法保存配置文件: {e}")
        sys.exit(1)


@click.group()
def config() -> None:
    """配置管理

    管理 Mnemos CLI 的配置，支持多环境配置

    \b
    子命令:
      set     设置配置项
      get     获取配置项
      list    列出所有配置
      unset   删除配置项
      reset   重置配置
    """
    pass


@config.command()
@click.argument("key")
@click.argument("value")
@click.option(
    "--env",
    default="default",
    help="环境名称",
    show_default=True,
)
def set(key: str, value: str, env: str) -> None:
    """设置配置项

    \b
    示例:
      # 设置 API 地址
      mnemos config set api_url http://localhost:8000

      # 设置默认租户
      mnemos config set tenant_id myapp

      # 为特定环境设置配置
      mnemos config set api_url https://api.prod.example.com --env prod
    """
    config_data = load_config()

    # 确保环境配置存在
    if env not in config_data:
        config_data[env] = {}

    # 类型转换
    if value.lower() == "true":
        typed_value: Any = True
    elif value.lower() == "false":
        typed_value = False
    elif value.isdigit():
        typed_value = int(value)
    elif value.replace(".", "", 1).isdigit():
        typed_value = float(value)
    else:
        typed_value = value

    config_data[env][key] = typed_value
    save_config(config_data)

    echo_success(f"配置已设置: {env}.{key} = {typed_value}")


@config.command()
@click.argument("key")
@click.option(
    "--env",
    default="default",
    help="环境名称",
    show_default=True,
)
def get(key: str, env: str) -> None:
    """获取配置项

    \b
    示例:
      mnemos config get api_url
      mnemos config get tenant_id --env prod
    """
    config_data = load_config()

    if env not in config_data:
        echo_error(f"环境 '{env}' 不存在")
        sys.exit(1)

    if key not in config_data[env]:
        echo_error(f"配置项 '{key}' 不存在")
        sys.exit(1)

    value = config_data[env][key]
    click.echo(value)


@config.command()
@click.option(
    "--env",
    help="环境名称（可选，不指定则显示所有环境）",
)
def list(env: Optional[str]) -> None:
    """列出所有配置

    \b
    示例:
      # 列出所有环境的配置
      mnemos config list

      # 列出特定环境的配置
      mnemos config list --env prod
    """
    config_data = load_config()

    if not config_data:
        echo_info("未找到配置")
        return

    if env:
        # 显示特定环境
        if env not in config_data:
            echo_error(f"环境 '{env}' 不存在")
            sys.exit(1)

        click.echo(click.style(f"环境: {env}", fg="yellow", bold=True))
        for key, value in config_data[env].items():
            click.echo(f"  {key}: {value}")
    else:
        # 显示所有环境
        for env_name, env_config in config_data.items():
            click.echo(click.style(f"环境: {env_name}", fg="yellow", bold=True))
            for key, value in env_config.items():
                click.echo(f"  {key}: {value}")
            click.echo()


@config.command()
@click.argument("key")
@click.option(
    "--env",
    default="default",
    help="环境名称",
    show_default=True,
)
def unset(key: str, env: str) -> None:
    """删除配置项

    \b
    示例:
      mnemos config unset api_url
      mnemos config unset tenant_id --env prod
    """
    config_data = load_config()

    if env not in config_data:
        echo_error(f"环境 '{env}' 不存在")
        sys.exit(1)

    if key not in config_data[env]:
        echo_error(f"配置项 '{key}' 不存在")
        sys.exit(1)

    del config_data[env][key]
    save_config(config_data)

    echo_success(f"配置已删除: {env}.{key}")


@config.command()
@click.option(
    "--confirm",
    is_flag=True,
    help="确认重置",
)
def reset(confirm: bool) -> None:
    """重置配置

    删除所有配置，恢复默认状态

    \b
    示例:
      mnemos config reset --confirm
    """
    if not confirm:
        echo_warning("此操作将删除所有配置，请使用 --confirm 确认")
        sys.exit(1)

    if CONFIG_FILE.exists():
        CONFIG_FILE.unlink()
        echo_success("配置已重置")
    else:
        echo_info("配置文件不存在，无需重置")


@config.command()
def path() -> None:
    """显示配置文件路径

    \b
    示例:
      mnemos config path
    """
    click.echo(str(CONFIG_FILE))
