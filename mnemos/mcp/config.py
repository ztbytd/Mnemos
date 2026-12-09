"""
MCP Server 配置管理
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

# Claude Desktop 配置文件路径（根据操作系统不同）
if sys.platform == "win32":
    CLAUDE_CONFIG_DIR = Path.home() / "AppData" / "Roaming" / "Claude"
elif sys.platform == "darwin":
    CLAUDE_CONFIG_DIR = Path.home() / "Library" / "Application Support" / "Claude"
else:  # Linux
    CLAUDE_CONFIG_DIR = Path.home() / ".config" / "Claude"

CLAUDE_CONFIG_FILE = CLAUDE_CONFIG_DIR / "claude_desktop_config.json"


def get_mnemos_config() -> dict[str, Any]:
    """
    获取 Mnemos MCP Server 的配置。

    Returns:
        配置字典
    """
    return {
        "command": "python" if sys.platform == "win32" else "python3",
        "args": ["-m", "mnemos.mcp.server"],
        "env": {
            "MNEMOS_API_URL": os.getenv("MNEMOS_API_URL", "http://localhost:8000"),
            "MNEMOS_TENANT_ID": os.getenv("MNEMOS_TENANT_ID", "default"),
            "MNEMOS_USER_ID": os.getenv("MNEMOS_USER_ID", "default"),
            "MNEMOS_AGENT_ID": os.getenv("MNEMOS_AGENT_ID", "default"),
            "MNEMOS_API_KEY": os.getenv("MNEMOS_API_KEY", ""),
        },
    }


def load_claude_config() -> dict[str, Any]:
    """
    加载 Claude Desktop 配置文件。

    Returns:
        配置字典，如果文件不存在则返回空字典
    """
    if not CLAUDE_CONFIG_FILE.exists():
        return {}

    try:
        with open(CLAUDE_CONFIG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"警告: {CLAUDE_CONFIG_FILE} 不是有效的 JSON 文件", file=sys.stderr)
        return {}


def save_claude_config(config: dict[str, Any]) -> None:
    """
    保存 Claude Desktop 配置文件。

    Args:
        config: 配置字典
    """
    # 确保目录存在
    CLAUDE_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # 保存配置
    with open(CLAUDE_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def install_mcp_server(
    api_url: str = "http://localhost:8000",
    tenant_id: str = "default",
    user_id: str = "default",
    agent_id: str = "default",
    api_key: str = "",
) -> bool:
    """
    将 Mnemos MCP Server 安装到 Claude Desktop。

    Args:
        api_url: Mnemos API 地址
        tenant_id: 默认租户 ID
        user_id: MCP 客户端绑定的用户 ID
        agent_id: MCP 客户端绑定的 Agent ID

    Returns:
        是否安装成功
    """
    try:
        # 加载现有配置
        config = load_claude_config()

        # 确保有 mcpServers 字段
        if "mcpServers" not in config:
            config["mcpServers"] = {}

        # 添加 Mnemos 配置
        config["mcpServers"]["mnemos"] = {
            "command": "python" if sys.platform == "win32" else "python3",
            "args": ["-m", "mnemos.mcp.server"],
            "env": {
                "MNEMOS_API_URL": api_url,
                "MNEMOS_TENANT_ID": tenant_id,
                "MNEMOS_USER_ID": user_id,
                "MNEMOS_AGENT_ID": agent_id,
                "MNEMOS_API_KEY": api_key,
            },
        }

        # 保存配置
        save_claude_config(config)

        print(f"✓ Mnemos MCP Server 已成功安装到 Claude Desktop")
        print(f"  配置文件: {CLAUDE_CONFIG_FILE}")
        print(f"  API 地址: {api_url}")
        print(f"  租户 ID: {tenant_id}")
        print(f"  用户 ID: {user_id}")
        print(f"  Agent ID: {agent_id}")
        print()
        print("请重启 Claude Desktop 以加载新配置。")

        return True

    except Exception as e:
        print(f"✗ 安装失败: {e}", file=sys.stderr)
        return False


def uninstall_mcp_server() -> bool:
    """
    从 Claude Desktop 卸载 Mnemos MCP Server。

    Returns:
        是否卸载成功
    """
    try:
        # 加载现有配置
        config = load_claude_config()

        # 检查是否已安装
        if "mcpServers" not in config or "mnemos" not in config["mcpServers"]:
            print("Mnemos MCP Server 未安装")
            return True

        # 移除 Mnemos 配置
        del config["mcpServers"]["mnemos"]

        # 如果 mcpServers 为空，移除该字段
        if not config["mcpServers"]:
            del config["mcpServers"]

        # 保存配置
        save_claude_config(config)

        print("✓ Mnemos MCP Server 已成功卸载")
        print("请重启 Claude Desktop 以应用更改。")

        return True

    except Exception as e:
        print(f"✗ 卸载失败: {e}", file=sys.stderr)
        return False


def show_config() -> None:
    """
    显示当前 Claude Desktop 配置。
    """
    try:
        config = load_claude_config()

        if not config:
            print("Claude Desktop 配置文件不存在或为空")
            return

        if "mcpServers" not in config:
            print("未配置任何 MCP Server")
            return

        print("Claude Desktop MCP Servers:")
        print()
        for name, server_config in config["mcpServers"].items():
            print(f"  [{name}]")
            print(f"    Command: {server_config.get('command')}")
            print(f"    Args: {' '.join(server_config.get('args', []))}")
            if "env" in server_config:
                print("    Environment:")
                for key, value in server_config["env"].items():
                    print(f"      {key}={value}")
            print()

    except Exception as e:
        print(f"✗ 读取配置失败: {e}", file=sys.stderr)


def validate_config() -> bool:
    """
    验证 Mnemos MCP Server 配置。

    Returns:
        配置是否有效
    """
    config = load_claude_config()

    if "mcpServers" not in config or "mnemos" not in config["mcpServers"]:
        print("✗ Mnemos MCP Server 未安装")
        return False

    mnemos_config = config["mcpServers"]["mnemos"]

    # 检查必需字段
    if "command" not in mnemos_config:
        print("✗ 配置缺少 'command' 字段")
        return False

    if "args" not in mnemos_config or "-m" not in mnemos_config["args"]:
        print("✗ 配置缺少正确的 'args' 字段")
        return False

    print("✓ 配置验证通过")
    return True
