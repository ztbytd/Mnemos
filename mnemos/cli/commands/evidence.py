"""evidence 命令 - 查看证据链"""

import sys

import click

from mnemos.cli.utils import (
    ApiClient,
    ApiError,
    echo_error,
    echo_success,
    format_json,
)


@click.command()
@click.argument("memory_id", type=int)
@click.pass_context
def evidence(
    ctx: click.Context,
    memory_id: int,
) -> None:
    """查看证据链

    显示指定记忆的完整证据链，包括原始事件和冲突历史

    \b
    示例:
      mnemos evidence 123
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.get_evidence(memory_id)

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        else:
            # pretty 格式
            memory = result["memory"]
            events = result["source_events"]
            conflicts = result.get("conflicts", [])

            echo_success(f"记忆 #{memory_id} 的证据链")
            click.echo()

            # 记忆信息
            click.echo(click.style("记忆信息:", fg="yellow", bold=True))
            click.echo(f"  ID: {memory['memory_id']}")
            click.echo(f"  类型: {memory['memory_type']}")
            click.echo(f"  内容: {memory['content']}")
            click.echo(f"  置信度: {memory['confidence']:.2f}")
            click.echo(f"  状态: {'有效' if memory['is_valid'] else '已失效'}")
            click.echo()

            # 来源事件
            click.echo(click.style("来源事件:", fg="yellow", bold=True))
            for i, event in enumerate(events, 1):
                click.echo(f"  [{i}] {click.style('事件 ID', fg='cyan')}: {event['event_id']}")
                click.echo(f"      {click.style('时间', fg='cyan')}: {event['created_at']}")
                click.echo(f"      {click.style('类型', fg='cyan')}: {event['event_type']}")
                click.echo(f"      {click.style('内容', fg='cyan')}: {event['content']}")
                click.echo()

            # 冲突历史
            if conflicts:
                click.echo(click.style("冲突历史:", fg="yellow", bold=True))
                for i, conflict in enumerate(conflicts, 1):
                    click.echo(f"  [{i}] {click.style('冲突 ID', fg='cyan')}: {conflict['conflict_id']}")
                    click.echo(f"      {click.style('类型', fg='cyan')}: {conflict['conflict_type']}")
                    click.echo(f"      {click.style('检测时间', fg='cyan')}: {conflict['detected_at']}")
                    click.echo(f"      {click.style('说明', fg='cyan')}: {conflict.get('explanation', 'N/A')}")
                    click.echo()

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
