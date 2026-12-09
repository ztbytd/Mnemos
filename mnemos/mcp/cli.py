"""
Mnemos MCP Server 安装/管理 CLI
"""

import sys
from typing import Optional

import click

from .config import (
    install_mcp_server,
    show_config,
    uninstall_mcp_server,
    validate_config,
)


@click.group()
def cli() -> None:
    """Mnemos MCP Server 管理工具"""
    pass


@cli.command()
@click.option(
    "--api-url",
    default="http://localhost:8000",
    help="Mnemos API 地址",
    show_default=True,
)
@click.option(
    "--tenant-id",
    default="default",
    help="默认租户 ID",
    show_default=True,
)
@click.option(
    "--user-id",
    default="default",
    help="绑定用户 ID",
    show_default=True,
)
@click.option(
    "--agent-id",
    default="default",
    help="绑定 Agent ID",
    show_default=True,
)
@click.option("--api-key", envvar="MNEMOS_API_KEY", required=True, help="租户接入 API Key")
def install(
    api_url: str,
    tenant_id: str,
    user_id: str,
    agent_id: str,
    api_key: str,
) -> None:
    """安装 Mnemos MCP Server 到 Claude Desktop"""
    click.echo("正在安装 Mnemos MCP Server...")
    click.echo()

    if install_mcp_server(
        api_url=api_url,
        tenant_id=tenant_id,
        user_id=user_id,
        agent_id=agent_id,
        api_key=api_key,
    ):
        sys.exit(0)
    else:
        sys.exit(1)


@cli.command()
def uninstall() -> None:
    """从 Claude Desktop 卸载 Mnemos MCP Server"""
    click.echo("正在卸载 Mnemos MCP Server...")
    click.echo()

    if uninstall_mcp_server():
        sys.exit(0)
    else:
        sys.exit(1)


@cli.command()
def config() -> None:
    """显示当前 Claude Desktop 配置"""
    show_config()


@cli.command()
def validate() -> None:
    """验证 Mnemos MCP Server 配置"""
    if validate_config():
        sys.exit(0)
    else:
        sys.exit(1)


@cli.command()
def test() -> None:
    """测试 MCP Server 是否正常工作"""
    click.echo("测试 Mnemos MCP Server...")
    click.echo()

    try:
        import httpx

        # 测试 API 连接
        api_url = click.prompt("请输入 Mnemos API 地址", default="http://localhost:8000")

        click.echo(f"正在连接 {api_url}...")

        try:
            import asyncio

            async def check_health() -> dict:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.get(f"{api_url}/health")
                    response.raise_for_status()
                    return response.json()

            result = asyncio.run(check_health())

            click.echo("✓ API 连接成功")
            click.echo(f"  状态: {result.get('status', 'unknown')}")
            click.echo()

        except Exception as e:
            click.echo(f"✗ API 连接失败: {e}", err=True)
            click.echo()
            click.echo("请确保:")
            click.echo("  1. Mnemos API 服务正在运行")
            click.echo("  2. API 地址正确")
            click.echo("  3. 网络连接正常")
            sys.exit(1)

        # 验证配置
        click.echo("验证配置...")
        if validate_config():
            click.echo()
            click.echo("✓ 所有测试通过")
            sys.exit(0)
        else:
            sys.exit(1)

    except Exception as e:
        click.echo(f"✗ 测试失败: {e}", err=True)
        sys.exit(1)


def main() -> None:
    """CLI 入口"""
    cli()


if __name__ == "__main__":
    main()
