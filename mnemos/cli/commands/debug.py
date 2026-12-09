"""debug 命令 - 调试工具"""

import sys

import click

from mnemos.cli.utils import (
    ApiClient,
    ApiError,
    echo_error,
    echo_success,
    echo_warning,
    echo_info,
    format_json,
)


@click.command()
@click.option(
    "--tenant",
    help="租户 ID",
)
@click.option(
    "--user",
    help="用户 ID",
)
@click.option(
    "--trace",
    is_flag=True,
    help="显示完整调用链路",
)
@click.pass_context
def debug(
    ctx: click.Context,
    tenant: str,
    user: str,
    trace: bool,
) -> None:
    """调试工具

    显示系统状态和诊断信息，帮助快速定位问题

    \b
    示例:
      # 查看系统状态
      mnemos debug

      # 查看特定租户的状态
      mnemos debug --tenant myapp

      # 查看特定用户的状态
      mnemos debug --tenant myapp --user alice

      # 显示完整调用链路
      mnemos debug --trace
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            # 健康检查
            echo_info("正在检查系统状态...")
            health_result = client.health()

            if output_format == "json":
                output = {
                    "health": health_result,
                }
                click.echo(format_json(output))
            else:
                # 系统状态
                click.echo(click.style("系统状态:", fg="yellow", bold=True))
                status = health_result.get("status", "unknown")

                if status == "healthy":
                    echo_success("服务健康")
                elif status == "degraded":
                    echo_warning("服务降级")
                else:
                    echo_error("服务不健康")

                click.echo()

                # 组件状态
                if "components" in health_result:
                    click.echo(click.style("组件状态:", fg="yellow", bold=True))
                    for component, component_status in health_result["components"].items():
                        status_symbol = "✓" if component_status == "healthy" else "✗"
                        status_color = "green" if component_status == "healthy" else "red"
                        click.echo(
                            f"  {status_symbol} {component}: "
                            f"{click.style(component_status, fg=status_color)}"
                        )
                    click.echo()

                # 如果指定了租户，显示租户统计
                if tenant:
                    echo_info(f"正在获取租户 '{tenant}' 的统计信息...")
                    try:
                        stats_result = client.stats(tenant_id=tenant, user_id=user)

                        click.echo(click.style("存储统计:", fg="yellow", bold=True))
                        click.echo(f"  L0 原始事件: {stats_result.get('l0_count', 0)} 条")
                        click.echo(f"  L1 结构化记忆: {stats_result.get('l1_count', 0)} 条")
                        click.echo(f"  L2 向量记忆: {stats_result.get('l2_count', 0)} 条")
                        click.echo()

                        click.echo(click.style("召回统计:", fg="yellow", bold=True))
                        click.echo(f"  平均延迟: {stats_result.get('avg_recall_latency', 0):.2f} ms")
                        click.echo(f"  P95 延迟: {stats_result.get('p95_recall_latency', 0):.2f} ms")
                        click.echo(f"  P99 延迟: {stats_result.get('p99_recall_latency', 0):.2f} ms")
                        click.echo()

                        click.echo(click.style("成本统计:", fg="yellow", bold=True))
                        click.echo(f"  LLM 调用次数: {stats_result.get('llm_calls', 0)}")
                        click.echo(f"  Token 消耗: {stats_result.get('token_usage', 0)}")
                        click.echo(f"  预估成本: ${stats_result.get('estimated_cost', 0):.4f}")

                    except ApiError as e:
                        echo_warning(f"无法获取统计信息: {e}")

                # 追踪信息
                if trace:
                    click.echo()
                    click.echo(click.style("调用链路:", fg="yellow", bold=True))
                    echo_info("追踪功能正在开发中...")

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
