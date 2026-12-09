"""pytest 配置文件"""

import pytest


def pytest_configure(config):
    """注册自定义标记"""
    config.addinivalue_line("markers", "unit: Unit tests that don't require external services")
    config.addinivalue_line(
        "markers", "integration: Integration tests that require running API service"
    )
