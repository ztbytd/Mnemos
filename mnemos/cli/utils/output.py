"""CLI 输出格式化工具"""

import json
from typing import Any, Dict, List, Optional

import click


def echo_error(message: str) -> None:
    """输出错误信息"""
    click.secho(f"✗ {message}", fg="red", err=True)


def echo_success(message: str) -> None:
    """输出成功信息"""
    click.secho(f"✓ {message}", fg="green")


def echo_warning(message: str) -> None:
    """输出警告信息"""
    click.secho(f"⚠ {message}", fg="yellow")


def echo_info(message: str) -> None:
    """输出提示信息"""
    click.secho(f"ℹ {message}", fg="blue")


def format_json(data: Any, indent: int = 2) -> str:
    """格式化为 JSON"""
    return json.dumps(data, indent=indent, ensure_ascii=False)


def format_table(
    data: List[Dict[str, Any]],
    headers: Optional[List[str]] = None,
    max_width: int = 80,
) -> str:
    """格式化为表格

    Args:
        data: 数据列表
        headers: 表头列表，如果为 None 则从第一行数据推断
        max_width: 单列最大宽度

    Returns:
        格式化后的表格字符串
    """
    if not data:
        return ""

    # 推断表头
    if headers is None:
        headers = list(data[0].keys())

    # 计算每列的最大宽度
    col_widths = {}
    for header in headers:
        col_widths[header] = min(len(str(header)), max_width)
        for row in data:
            value = str(row.get(header, ""))
            col_widths[header] = min(max(col_widths[header], len(value)), max_width)

    # 构建表格
    lines = []

    # 表头
    header_line = " | ".join(
        str(header).ljust(col_widths[header]) for header in headers
    )
    lines.append(header_line)

    # 分隔线
    separator = "-+-".join("-" * col_widths[header] for header in headers)
    lines.append(separator)

    # 数据行
    for row in data:
        row_line = " | ".join(
            str(row.get(header, ""))[:max_width].ljust(col_widths[header])
            for header in headers
        )
        lines.append(row_line)

    return "\n".join(lines)


def format_pretty(data: Any, indent: int = 0) -> str:
    """格式化为美化输出

    Args:
        data: 要格式化的数据
        indent: 缩进级别

    Returns:
        格式化后的字符串
    """
    indent_str = "  " * indent

    if isinstance(data, dict):
        lines = []
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{indent_str}{click.style(key, fg='cyan')}:")
                lines.append(format_pretty(value, indent + 1))
            else:
                lines.append(
                    f"{indent_str}{click.style(key, fg='cyan')}: "
                    f"{click.style(str(value), fg='white')}"
                )
        return "\n".join(lines)

    elif isinstance(data, list):
        if not data:
            return f"{indent_str}[]"

        lines = []
        for i, item in enumerate(data, 1):
            if isinstance(item, (dict, list)):
                lines.append(f"{indent_str}[{i}]")
                lines.append(format_pretty(item, indent + 1))
            else:
                lines.append(f"{indent_str}[{i}] {item}")
        return "\n".join(lines)

    else:
        return f"{indent_str}{data}"


def truncate_text(text: str, max_length: int = 50) -> str:
    """截断文本

    Args:
        text: 要截断的文本
        max_length: 最大长度

    Returns:
        截断后的文本
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."
