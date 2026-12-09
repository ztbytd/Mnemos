"""write 命令 - 写入记忆"""

import json
import sys
from typing import Optional

import click

from mnemos.cli.utils import ApiClient, ApiError, echo_error, echo_success, format_json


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
    help="接入方 Agent ID",
)
@click.option(
    "--content",
    required=True,
    help="内容文本",
)
@click.option(
    "--event-type",
    default="message",
    help="事件类型",
    show_default=True,
)
@click.option(
    "--event-id",
    help="事件 ID（可选，用于幂等性）",
)
@click.option(
    "--session-id",
    help="会话 ID（可选）",
)
@click.option(
    "--metadata",
    help="元数据（JSON 格式）",
)
@click.pass_context
def write(
    ctx: click.Context,
    tenant: str,
    user: str,
    agent_id: str,
    content: str,
    event_type: str,
    event_id: Optional[str],
    session_id: Optional[str],
    metadata: Optional[str],
) -> None:
    """写入记忆

    \b
    示例:
      # 基本用法
      mnemos write --tenant myapp --user alice --content "我喜欢吃苹果"

      # 指定接入 Agent
      mnemos write --tenant myapp --user alice --agent-id roleplay-agent --content "我穿越到了天成大陆"

      # 指定事件 ID（幂等性）
      mnemos write --tenant myapp --user alice --content "..." --event-id evt_123

      # 添加元数据
      mnemos write --tenant myapp --user alice --content "..." --metadata '{"source": "chat"}'
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    # 解析元数据
    metadata_dict = None
    if metadata:
        try:
            metadata_dict = json.loads(metadata)
        except json.JSONDecodeError as e:
            echo_error(f"元数据 JSON 格式错误: {e}")
            sys.exit(1)

    # 构造内容对象
    content_obj = {
        "text": content,
    }

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.write(
                tenant_id=tenant,
                user_id=user,
                agent_id=agent_id,
                content=content_obj,
                event_type=event_type,
                event_id=event_id,
                session_id=session_id,
                metadata=metadata_dict,
            )

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        else:
            echo_success(f"记忆已写入")
            click.echo(f"  事件 ID: {result['event_id']}")
            click.echo(f"  状态: {result['status']}")
            click.echo(f"  Agent ID: {result['agent_id']}")
            click.echo(f"  抽取队列: {'是' if result['extraction_queued'] else '否'}")
            click.echo(f"  创建时间: {result['created_at']}")

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
