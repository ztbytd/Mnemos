"""SDK 包初始化测试"""

import pytest


def test_import_client():
    """测试导入客户端"""
    from mnemos_sdk import MnemosClient

    assert MnemosClient is not None


def test_import_exceptions():
    """测试导入异常类"""
    from mnemos_sdk import (
        MnemosError,
        MnemosConnectionError,
        MnemosAPIError,
        MnemosValidationError,
        MnemosTimeoutError,
    )

    assert MnemosError is not None
    assert MnemosConnectionError is not None
    assert MnemosAPIError is not None
    assert MnemosValidationError is not None
    assert MnemosTimeoutError is not None


def test_import_types():
    """测试导入数据类型"""
    from mnemos_sdk import (
        WriteRequest,
        WriteResponse,
        RecallRequest,
        RecallResponse,
        Memory,
        SourceRef,
        ValidPeriod,
        TimeRange,
    )

    assert WriteRequest is not None
    assert WriteResponse is not None
    assert RecallRequest is not None
    assert RecallResponse is not None
    assert Memory is not None
    assert SourceRef is not None
    assert ValidPeriod is not None
    assert TimeRange is not None


def test_version():
    """测试版本号"""
    from mnemos_sdk import __version__

    assert __version__ == "0.1.0"


def test_all_exports():
    """测试 __all__ 导出"""
    import mnemos_sdk

    assert hasattr(mnemos_sdk, "__all__")
    assert "MnemosClient" in mnemos_sdk.__all__
