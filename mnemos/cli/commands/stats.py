"""stats 命令 - 统计信息"""

import sys
from typing import Optional

import click

from mnemos.cli.utils import (
    ApiClient,
    ApiError,
    echo_error,
    echo_success,
    format_json,
    format_table,
)


@click.command()
@click.option(
    "--tenant",
    required=True,
    help="租户 ID",
)
@click.option(
    "--user",
    help="用户 ID（可选）",
)
@click.option(
    "--since",
    help="起始时间（例如: '7 days ago', '2024-01-01'）",
)
@click.pass_context
def stats(
    ctx: click.Context,
    tenant: str,
    user: Optional[str],
    since: Optional[str],
) -> None:
    """显示统计信息

    显示记忆数量、召回性能、成本等统计信息

    \b
    示例:
      # 查看租户统计
      mnemos stats --tenant myapp

      # 查看特定用户统计
      mnemos stats --tenant myapp --user alice

      # 查看最近 7 天的统计
      mnemos stats --tenant myapp --since "7 days ago"
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.stats(
                tenant_id=tenant,
                user_id=user,
                since=since,
            )

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        elif output_format == "table":
            # 表格格式
            table_data = [
                {"指标": "L0 原始事件", "数值": result.get("l0_count", 0)},
                {"指标": "L1 结构化记忆", "数值": result.get("l1_count", 0)},
                {"指标": "L2 向量记忆", "数值": result.get("l2_count", 0)},
                {"指标": "平均召回延迟 (ms)", "数值": f"{result.get('avg_recall_latency', 0):.2f}"},
                {"指标": "P95 召回延迟 (ms)", "数值": f"{result.get('p95_recall_latency', 0):.2f}"},
                {"指标": "P99 召回延迟 (ms)", "数值": f"{result.get('p99_recall_latency', 0):.2f}"},
                {"指标": "LLM 调用次数", "数值": result.get("llm_calls", 0)},
                {"指标": "Token 消耗", "数值": result.get("token_usage", 0)},
                {"指标": "预估成本 ($)", "数值": f"{result.get('estimated_cost', 0):.4f}"},
            ]
            click.echo(format_table(table_data))
        else:
            # pretty 格式
            echo_success("统计信息")
            click.echo()

            # 基本信息
            click.echo(f"  租户: {tenant}")
            if user:
                click.echo(f"  用户: {user}")
            if since:
                click.echo(f"  时间范围: {since} 至今")
            click.echo()

            # 存储统计
            click.echo(click.style("存储统计:", fg="yellow", bold=True))
            click.echo(f"  L0 原始事件: {result.get('l0_count', 0)} 条")
            click.echo(f"  L1 结构化记忆: {result.get('l1_count', 0)} 条")
            click.echo(f"  L2 向量记忆: {result.get('l2_count', 0)} 条")
            click.echo()

            # 召回性能统计
            click.echo(click.style("召回性能:", fg="yellow", bold=True))
            click.echo(f"  平均延迟: {result.get('avg_recall_latency', 0):.2f} ms")
            click.echo(f"  P95 延迟: {result.get('p95_recall_latency', 0):.2f} ms")
            click.echo(f"  P99 延迟: {result.get('p99_recall_latency', 0):.2f} ms")
            click.echo()

            # 成本统计
            click.echo(click.style("成本统计:", fg="yellow", bold=True))
            click.echo(f"  LLM 调用次数: {result.get('llm_calls', 0)}")
            click.echo(f"  Token 消耗: {result.get('token_usage', 0)}")
            click.echo(f"  预估成本: ${result.get('estimated_cost', 0):.4f}")

            # 分场景统计
            if "by_scenario" in result:
                click.echo()
                click.echo(click.style("分场景统计:", fg="yellow", bold=True))
                for scenario, scenario_stats in result["by_scenario"].items():
                    click.echo(f"  {scenario}:")
                    click.echo(f"    召回次数: {scenario_stats.get('count', 0)}")
                    click.echo(f"    平均延迟: {scenario_stats.get('avg_latency', 0):.2f} ms")

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
