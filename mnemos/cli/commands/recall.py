"""recall 命令 - 召回记忆"""

import sys

import click

from mnemos.cli.utils import (
    ApiClient,
    ApiError,
    echo_error,
    echo_success,
    echo_info,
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
    required=True,
    help="用户 ID",
)
@click.option(
    "--agent-id",
    default="default",
    show_default=True,
    help="只召回该 Agent 的记忆",
)
@click.option(
    "--query",
    required=True,
    help="查询文本",
)
@click.option(
    "--limit",
    default=10,
    type=int,
    help="最大返回数量",
    show_default=True,
)
@click.option(
    "--min-confidence",
    default=0.5,
    type=float,
    help="最小置信度",
    show_default=True,
)
@click.pass_context
def recall(
    ctx: click.Context,
    tenant: str,
    user: str,
    agent_id: str,
    query: str,
    limit: int,
    min_confidence: float,
) -> None:
    """召回记忆

    \b
    示例:
      # 基本用法
      mnemos recall --tenant myapp --user alice --query "喜欢什么水果"

      # 查询指定 Agent 的记忆
      mnemos recall --tenant myapp --user alice --agent-id roleplay-agent --query "我是谁"

      # 指定召回数量
      mnemos recall --tenant myapp --user alice --query "..." --limit 5

      # 指定最小置信度
      mnemos recall --tenant myapp --user alice --query "..." --min-confidence 0.7

    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.recall(
                tenant_id=tenant,
                user_id=user,
                agent_id=agent_id,
                query=query,
                limit=limit,
                min_confidence=min_confidence,
            )

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        elif output_format == "table":
            memories = result["memories"]
            if not memories:
                echo_info("未找到相关记忆")
            else:
                table_data = [
                    {
                        "ID": mem["memory_id"],
                        "类型": mem["memory_type"],
                        "内容": mem["content"][:50] + "..." if len(mem["content"]) > 50 else mem["content"],
                        "抽取置信度": f"{mem['confidence']:.2f}",
                        "召回分数": f"{mem['recall_score']:.2f}",
                    }
                    for mem in memories
                ]
                click.echo(format_table(table_data))
                click.echo()
                echo_info(f"共找到 {result['total']} 条记忆")
        else:
            # pretty 格式
            memories = result["memories"]
            if not memories:
                echo_info("未找到相关记忆")
            else:
                echo_success(f"找到 {result['total']} 条记忆")
                click.echo()

                for i, mem in enumerate(memories, 1):
                    click.echo(f"[{i}] {click.style('记忆 ID', fg='cyan')}: {mem['memory_id']}")
                    click.echo(f"    {click.style('类型', fg='cyan')}: {mem['memory_type']}")
                    click.echo(f"    {click.style('内容', fg='cyan')}: {mem['content']}")
                    click.echo(f"    {click.style('抽取置信度', fg='cyan')}: {mem['confidence']:.2f}")
                    click.echo(f"    {click.style('召回分数', fg='cyan')}: {mem['recall_score']:.2f}")
                    click.echo(f"    {click.style('来源事件', fg='cyan')}: {', '.join(mem['source_ref']['event_ids'])}")
                    click.echo()

            # 显示元信息
            click.echo(click.style("召回信息:", fg="yellow"))
            click.echo(f"  检测意图: {result['detected_intent']}")
            click.echo(f"  意图置信度: {result['intent_confidence']:.2f}")
            click.echo(f"  召回策略: {result['retrieval_strategy']}")
            click.echo(f"  预估 Token: {result['estimated_tokens']}")

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
