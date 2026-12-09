"""测试 CLI 工具模块"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from click.testing import CliRunner

from mnemos.cli.main import cli


@pytest.fixture
def runner():
    """创建 CLI runner"""
    return CliRunner()


@pytest.fixture
def config_dir(tmp_path):
    """创建临时配置目录"""
    config_dir = tmp_path / ".mnemos"
    config_dir.mkdir()
    return config_dir


class TestWriteCommand:
    """测试 write 命令"""

    def test_write_basic(self, runner, monkeypatch):
        """测试基本写入"""
        # Mock API 客户端
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def write(self, **kwargs):
                assert kwargs["agent_id"] == "roleplay-agent"
                return {
                    "event_id": "evt_123",
                    "agent_id": "roleplay-agent",
                    "status": "accepted",
                    "extraction_queued": True,
                    "created_at": "2024-01-01T00:00:00Z",
                }

        monkeypatch.setattr("mnemos.cli.commands.write.ApiClient", MockApiClient)

        result = runner.invoke(
            cli,
            [
                "write",
                "--tenant", "myapp",
                "--user", "alice",
                "--agent-id", "roleplay-agent",
                "--content", "我喜欢吃苹果",
            ],
        )

        assert result.exit_code == 0
        assert "记忆已写入" in result.output
        assert "evt_123" in result.output

    def test_write_with_metadata(self, runner, monkeypatch):
        """测试带元数据的写入"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def write(self, **kwargs):
                assert kwargs["metadata"] == {"source": "chat"}
                return {
                    "event_id": "evt_123",
                    "agent_id": "default",
                    "status": "accepted",
                    "extraction_queued": True,
                    "created_at": "2024-01-01T00:00:00Z",
                }

        monkeypatch.setattr("mnemos.cli.commands.write.ApiClient", MockApiClient)

        result = runner.invoke(
            cli,
            [
                "write",
                "--tenant", "myapp",
                "--user", "alice",
                "--content", "测试内容",
                "--metadata", '{"source": "chat"}',
            ],
        )

        assert result.exit_code == 0


class TestRecallCommand:
    """测试 recall 命令"""

    def test_recall_does_not_accept_manual_intent(self, runner):
        result = runner.invoke(cli, ["recall", "--intent", "task"])

        assert result.exit_code != 0
        assert "No such option '--intent'" in result.output

    def test_recall_basic(self, runner, monkeypatch):
        """测试基本召回"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def recall(self, **kwargs):
                assert kwargs["agent_id"] == "roleplay-agent"
                return {
                    "memories": [
                        {
                            "memory_id": 1,
                            "content": "用户喜欢吃苹果",
                            "memory_type": "preference",
                            "confidence": 0.95,
                            "recall_score": 0.92,
                            "source_ref": {
                                "event_ids": ["evt_123"],
                                "created_at": "2024-01-01T00:00:00Z",
                            },
                        }
                    ],
                    "total": 1,
                    "detected_intent": "chat",
                    "intent_confidence": 0.85,
                    "retrieval_strategy": "semantic+keyword",
                    "estimated_tokens": 100,
                }

        monkeypatch.setattr("mnemos.cli.commands.recall.ApiClient", MockApiClient)

        result = runner.invoke(
            cli,
            [
                "recall",
                "--tenant", "myapp",
                "--user", "alice",
                "--agent-id", "roleplay-agent",
                "--query", "喜欢什么水果",
            ],
        )

        assert result.exit_code == 0
        assert "找到 1 条记忆" in result.output
        assert "用户喜欢吃苹果" in result.output

    def test_recall_json_format(self, runner, monkeypatch):
        """测试 JSON 格式输出"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def recall(self, **kwargs):
                return {
                    "memories": [],
                    "total": 0,
                    "detected_intent": "chat",
                    "intent_confidence": 0.85,
                    "retrieval_strategy": "semantic",
                    "estimated_tokens": 0,
                }

        monkeypatch.setattr("mnemos.cli.commands.recall.ApiClient", MockApiClient)

        result = runner.invoke(
            cli,
            [
                "--format", "json",
                "recall",
                "--tenant", "myapp",
                "--user", "alice",
                "--query", "测试",
            ],
        )

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "memories" in data
        assert data["total"] == 0


class TestHealthCommand:
    """测试 health 命令"""

    def test_health_healthy(self, runner, monkeypatch):
        """测试健康状态"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def health(self):
                return {
                    "status": "healthy",
                    "version": "0.1.0",
                    "components": {
                        "database": "healthy",
                        "redis": "healthy",
                        "celery": "healthy",
                    },
                }

        monkeypatch.setattr("mnemos.cli.commands.health.ApiClient", MockApiClient)

        result = runner.invoke(cli, ["health"])

        assert result.exit_code == 0
        assert "服务健康" in result.output
        assert "database" in result.output

    def test_health_degraded(self, runner, monkeypatch):
        """测试降级状态"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def health(self):
                return {
                    "status": "degraded",
                    "version": "0.1.0",
                }

        monkeypatch.setattr("mnemos.cli.commands.health.ApiClient", MockApiClient)

        result = runner.invoke(cli, ["health"])

        assert result.exit_code == 0
        assert "服务降级" in result.output


class TestConfigCommand:
    """测试 config 命令"""

    def test_config_set_and_get(self, runner, tmp_path, monkeypatch):
        """测试设置和获取配置"""
        config_file = tmp_path / "config.json"
        monkeypatch.setattr("mnemos.cli.commands.config.CONFIG_FILE", config_file)

        # 设置配置
        result = runner.invoke(
            cli,
            ["config", "set", "api_url", "http://localhost:8000"],
        )
        assert result.exit_code == 0
        assert "配置已设置" in result.output

        # 获取配置
        result = runner.invoke(
            cli,
            ["config", "get", "api_url"],
        )
        assert result.exit_code == 0
        assert "http://localhost:8000" in result.output

    def test_config_list(self, runner, tmp_path, monkeypatch):
        """测试列出配置"""
        config_file = tmp_path / "config.json"
        monkeypatch.setattr("mnemos.cli.commands.config.CONFIG_FILE", config_file)

        # 设置多个配置
        runner.invoke(cli, ["config", "set", "api_url", "http://localhost:8000"])
        runner.invoke(cli, ["config", "set", "tenant_id", "myapp"])

        # 列出配置
        result = runner.invoke(cli, ["config", "list"])
        assert result.exit_code == 0
        assert "api_url" in result.output
        assert "tenant_id" in result.output

    def test_config_unset(self, runner, tmp_path, monkeypatch):
        """测试删除配置"""
        config_file = tmp_path / "config.json"
        monkeypatch.setattr("mnemos.cli.commands.config.CONFIG_FILE", config_file)

        # 设置配置
        runner.invoke(cli, ["config", "set", "api_url", "http://localhost:8000"])

        # 删除配置
        result = runner.invoke(cli, ["config", "unset", "api_url"])
        assert result.exit_code == 0
        assert "配置已删除" in result.output

    def test_config_reset(self, runner, tmp_path, monkeypatch):
        """测试重置配置"""
        config_file = tmp_path / "config.json"
        monkeypatch.setattr("mnemos.cli.commands.config.CONFIG_FILE", config_file)

        # 设置配置
        runner.invoke(cli, ["config", "set", "api_url", "http://localhost:8000"])

        # 重置配置
        result = runner.invoke(cli, ["config", "reset", "--confirm"])
        assert result.exit_code == 0
        assert "配置已重置" in result.output


class TestEvidenceCommand:
    """测试 evidence 命令"""

    def test_evidence_basic(self, runner, monkeypatch):
        """测试查看证据链"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def get_evidence(self, memory_id):
                return {
                    "memory": {
                        "memory_id": memory_id,
                        "memory_type": "preference",
                        "content": "用户喜欢吃苹果",
                        "confidence": 0.95,
                        "is_valid": True,
                    },
                    "source_events": [
                        {
                            "event_id": "evt_123",
                            "event_type": "message",
                            "content": {"text": "我喜欢吃苹果"},
                            "created_at": "2024-01-01T00:00:00Z",
                        }
                    ],
                    "conflicts": [],
                }

        monkeypatch.setattr("mnemos.cli.commands.evidence.ApiClient", MockApiClient)

        result = runner.invoke(cli, ["evidence", "123"])

        assert result.exit_code == 0
        assert "证据链" in result.output
        assert "用户喜欢吃苹果" in result.output


class TestFeedbackCommand:
    """测试 feedback 命令"""

    def test_feedback_basic(self, runner, monkeypatch):
        """测试提交反馈"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def report_feedback(self, **kwargs):
                return {
                    "feedback_id": 1,
                    "memory_id": kwargs["memory_id"],
                    "feedback_type": kwargs["feedback_type"],
                    "comment": kwargs.get("comment"),
                }

        monkeypatch.setattr("mnemos.cli.commands.feedback.ApiClient", MockApiClient)

        result = runner.invoke(
            cli,
            [
                "feedback",
                "123",
                "--type", "incorrect",
                "--comment", "信息不对",
            ],
        )

        assert result.exit_code == 0
        assert "反馈已提交" in result.output


class TestDebugCommand:
    """测试 debug 命令"""

    def test_debug_basic(self, runner, monkeypatch):
        """测试调试工具"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def health(self):
                return {
                    "status": "healthy",
                    "version": "0.1.0",
                    "components": {
                        "database": "healthy",
                    },
                }

            def stats(self, **kwargs):
                return {
                    "l0_count": 100,
                    "l1_count": 50,
                    "l2_count": 20,
                }

        monkeypatch.setattr("mnemos.cli.commands.debug.ApiClient", MockApiClient)

        result = runner.invoke(cli, ["debug", "--tenant", "myapp"])

        assert result.exit_code == 0
        assert "系统状态" in result.output


class TestStatsCommand:
    """测试 stats 命令"""

    def test_stats_basic(self, runner, monkeypatch):
        """测试统计信息"""
        class MockApiClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def stats(self, **kwargs):
                return {
                    "l0_count": 100,
                    "l1_count": 50,
                    "l2_count": 20,
                    "avg_recall_latency": 150.5,
                    "p95_recall_latency": 320.0,
                    "p99_recall_latency": 450.0,
                    "llm_calls": 50,
                    "token_usage": 10000,
                    "estimated_cost": 0.05,
                }

        monkeypatch.setattr("mnemos.cli.commands.stats.ApiClient", MockApiClient)

        result = runner.invoke(cli, ["stats", "--tenant", "myapp"])

        assert result.exit_code == 0
        assert "统计信息" in result.output
        assert "100" in result.output  # l0_count
