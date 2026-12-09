"""
测试 MCP Server 配置管理功能
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from mnemos.mcp.config import (
    get_mnemos_config,
    install_mcp_server,
    load_claude_config,
    save_claude_config,
    uninstall_mcp_server,
    validate_config,
)


@pytest.fixture
def temp_config_dir(tmp_path: Path) -> Path:
    """创建临时配置目录"""
    config_dir = tmp_path / "claude"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


@pytest.fixture
def temp_config_file(temp_config_dir: Path) -> Path:
    """创建临时配置文件"""
    config_file = temp_config_dir / "claude_desktop_config.json"
    return config_file


def test_get_mnemos_config() -> None:
    """测试获取 Mnemos 配置"""
    config = get_mnemos_config()

    assert "command" in config
    assert "args" in config
    assert "-m" in config["args"]
    assert "mnemos.mcp.server" in config["args"]
    assert "env" in config


def test_load_claude_config_not_exists(temp_config_file: Path) -> None:
    """测试加载不存在的配置文件"""
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        config = load_claude_config()
        assert config == {}


def test_load_claude_config_exists(temp_config_file: Path) -> None:
    """测试加载已存在的配置文件"""
    # 创建测试配置
    test_config = {"mcpServers": {"test": {"command": "test"}}}
    with open(temp_config_file, "w", encoding="utf-8") as f:
        json.dump(test_config, f)

    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        config = load_claude_config()
        assert config == test_config


def test_save_claude_config(temp_config_file: Path) -> None:
    """测试保存配置文件"""
    test_config = {"mcpServers": {"test": {"command": "test"}}}

    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        save_claude_config(test_config)

    # 验证文件已创建
    assert temp_config_file.exists()

    # 验证内容正确
    with open(temp_config_file, encoding="utf-8") as f:
        saved_config = json.load(f)
    assert saved_config == test_config


def test_install_mcp_server(temp_config_file: Path) -> None:
    """测试安装 MCP Server"""
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        result = install_mcp_server(
            api_url="http://test:8000",
            tenant_id="test_tenant",
            user_id="test_user",
            agent_id="test-agent",
        )

    assert result is True
    assert temp_config_file.exists()

    # 验证配置内容
    with open(temp_config_file, encoding="utf-8") as f:
        config = json.load(f)

    assert "mcpServers" in config
    assert "mnemos" in config["mcpServers"]

    mnemos_config = config["mcpServers"]["mnemos"]
    assert "command" in mnemos_config
    assert "args" in mnemos_config
    assert "env" in mnemos_config
    assert mnemos_config["env"]["MNEMOS_API_URL"] == "http://test:8000"
    assert mnemos_config["env"]["MNEMOS_TENANT_ID"] == "test_tenant"
    assert mnemos_config["env"]["MNEMOS_USER_ID"] == "test_user"
    assert mnemos_config["env"]["MNEMOS_AGENT_ID"] == "test-agent"


def test_install_mcp_server_preserves_existing(temp_config_file: Path) -> None:
    """测试安装时保留现有配置"""
    # 创建现有配置
    existing_config = {
        "mcpServers": {
            "other": {"command": "other"},
        }
    }
    with open(temp_config_file, "w", encoding="utf-8") as f:
        json.dump(existing_config, f)

    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        install_mcp_server()

    # 验证现有配置被保留
    with open(temp_config_file, encoding="utf-8") as f:
        config = json.load(f)

    assert "other" in config["mcpServers"]
    assert "mnemos" in config["mcpServers"]


def test_uninstall_mcp_server(temp_config_file: Path) -> None:
    """测试卸载 MCP Server"""
    # 先安装
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        install_mcp_server()

        # 然后卸载
        result = uninstall_mcp_server()

    assert result is True

    # 验证配置已被移除
    with open(temp_config_file, encoding="utf-8") as f:
        config = json.load(f)

    assert "mnemos" not in config.get("mcpServers", {})


def test_uninstall_not_installed(temp_config_file: Path) -> None:
    """测试卸载未安装的 MCP Server"""
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        result = uninstall_mcp_server()

    assert result is True


def test_validate_config_not_installed(temp_config_file: Path) -> None:
    """测试验证未安装的配置"""
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        result = validate_config()

    assert result is False


def test_validate_config_valid(temp_config_file: Path) -> None:
    """测试验证有效配置"""
    # 先安装
    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        install_mcp_server()

        # 验证配置
        result = validate_config()

    assert result is True


def test_validate_config_missing_command(temp_config_file: Path) -> None:
    """测试验证缺少 command 的配置"""
    # 创建不完整的配置
    invalid_config = {
        "mcpServers": {
            "mnemos": {
                "args": ["-m", "mnemos.mcp.server"],
            }
        }
    }
    with open(temp_config_file, "w", encoding="utf-8") as f:
        json.dump(invalid_config, f)

    with patch("mnemos.mcp.config.CLAUDE_CONFIG_FILE", temp_config_file):
        result = validate_config()

    assert result is False
