"""health 命令 - 健康检查"""

import sys

import click

from mnemos.cli.utils import (
    ApiClient,
    ApiError,
    echo_error,
    echo_success,
    echo_warning,
    format_json,
)


@click.command()
@click.pass_context
def health(ctx: click.Context) -> None:
    """健康检查

    检查 Mnemos API 服务的健康状态

    \b
    示例:
      mnemos health
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.health()

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        else:
            status = result.get("status", "unknown")

            if status == "healthy":
                echo_success(f"服务健康")
            elif status == "degraded":
                echo_warning(f"服务降级")
            else:
                echo_error(f"服务不健康")

            click.echo()
            click.echo(f"  API URL: {api_url}")
            click.echo(f"  状态: {status}")
            click.echo(f"  版本: {result.get('version', 'unknown')}")

            # 显示组件状态
            if "components" in result:
                click.echo()
                click.echo(click.style("组件状态:", fg="yellow"))
                for component, component_status in result["components"].items():
                    status_symbol = "✓" if component_status == "healthy" else "✗"
                    status_color = "green" if component_status == "healthy" else "red"
                    click.echo(
                        f"  {status_symbol} {component}: "
                        f"{click.style(component_status, fg=status_color)}"
                    )

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
