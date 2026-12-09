"""Mnemos CLI 主入口

提供命令行工具，方便开发者调试、管理和监控 Mnemos
"""

import sys
from typing import Optional

import click

from mnemos import __version__
from .commands import write, recall, evidence, feedback, health, config, debug, stats
from .utils.output import echo_error, echo_success


@click.group()
@click.version_option(version=__version__, prog_name="mnemos")
@click.option(
    "--api-url",
    envvar="MNEMOS_API_URL",
    default="http://localhost:8000",
    help="Mnemos API 地址",
    show_default=True,
)
@click.option(
    "--tenant",
    envvar="MNEMOS_TENANT_ID",
    help="租户 ID",
)
@click.option("--api-key", envvar="MNEMOS_API_KEY", help="租户接入 API Key")
@click.option("--admin-key", envvar="MNEMOS_ADMIN_API_KEY", help="运营管理 API Key")
@click.option(
    "--format",
    type=click.Choice(["json", "table", "pretty"], case_sensitive=False),
    default="pretty",
    help="输出格式",
    show_default=True,
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="显示详细信息",
)
@click.pass_context
def cli(
    ctx: click.Context,
    api_url: str,
    tenant: Optional[str],
    api_key: Optional[str],
    admin_key: Optional[str],
    format: str,
    verbose: bool,
) -> None:
    """Mnemos - 高性能分级记忆系统 CLI

    \b
    命令列表:
      write       写入记忆
      recall      召回记忆
      evidence    查看证据链
      feedback    管理反馈
      health      健康检查
      config      配置管理
      debug       调试工具
      stats       统计信息

    \b
    环境变量:
      MNEMOS_API_URL      API 地址
      MNEMOS_TENANT_ID    默认租户 ID

    \b
    示例:
      # 写入记忆
      mnemos write --tenant myapp --user alice --content "我喜欢吃苹果"

      # 召回记忆
      mnemos recall --tenant myapp --user alice --query "喜欢什么水果"

      # 健康检查
      mnemos health
    """
    # 初始化 context
    ctx.ensure_object(dict)
    ctx.obj["api_url"] = api_url
    ctx.obj["tenant"] = tenant
    ctx.obj["api_key"] = api_key
    ctx.obj["admin_key"] = admin_key
    ctx.obj["format"] = format
    ctx.obj["verbose"] = verbose


# 注册子命令
cli.add_command(write.write)
cli.add_command(recall.recall)
cli.add_command(evidence.evidence)
cli.add_command(feedback.feedback)
cli.add_command(health.health)
cli.add_command(config.config)
cli.add_command(debug.debug)
cli.add_command(stats.stats)


def main() -> None:
    """CLI 入口函数"""
    try:
        cli()
    except KeyboardInterrupt:
        echo_error("\n操作已取消")
        sys.exit(130)
    except Exception as e:
        echo_error(f"发生错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
