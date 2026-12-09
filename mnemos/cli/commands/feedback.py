"""feedback 命令 - 管理反馈"""

import sys
from typing import Optional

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
@click.option(
    "--type",
    "feedback_type",
    required=True,
    type=click.Choice(["incorrect", "outdated", "suspicious"], case_sensitive=False),
    help="反馈类型",
)
@click.option(
    "--comment",
    help="反馈评论",
)
@click.pass_context
def feedback(
    ctx: click.Context,
    memory_id: int,
    feedback_type: str,
    comment: Optional[str],
) -> None:
    """报告反馈

    对记忆进行反馈标记，帮助改进系统质量

    \b
    反馈类型:
      incorrect   - 记忆内容不正确
      outdated    - 记忆已过时
      suspicious  - 记忆可疑，需要复核

    \b
    示例:
      # 标记为不正确
      mnemos feedback 123 --type incorrect --comment "这个信息不对"

      # 标记为过时
      mnemos feedback 123 --type outdated

      # 标记为可疑
      mnemos feedback 123 --type suspicious --comment "需要确认"
    """
    api_url = ctx.obj["api_url"]
    output_format = ctx.obj["format"]
    verbose = ctx.obj["verbose"]

    try:
        with ApiClient(api_url, api_key=ctx.obj.get("api_key"), admin_key=ctx.obj.get("admin_key"), verbose=verbose) as client:
            result = client.report_feedback(
                memory_id=memory_id,
                feedback_type=feedback_type,
                comment=comment,
            )

        # 输出结果
        if output_format == "json":
            click.echo(format_json(result))
        else:
            echo_success(f"反馈已提交")
            click.echo(f"  反馈 ID: {result['feedback_id']}")
            click.echo(f"  记忆 ID: {result['memory_id']}")
            click.echo(f"  反馈类型: {result['feedback_type']}")
            if result.get("comment"):
                click.echo(f"  评论: {result['comment']}")

    except ApiError as e:
        echo_error(str(e))
        sys.exit(1)
