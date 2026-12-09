#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SDK 功能验证脚本"""

import sys
import io

# 设置 stdout 为 UTF-8 编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def test_import():
    """测试导入"""
    print("1. 测试导入...")
    try:
        from mnemos_sdk import (
            MnemosClient,
            MnemosError,
            MnemosConnectionError,
            MnemosAPIError,
            MnemosValidationError,
            MnemosTimeoutError,
        )
        print("   ✓ 所有模块导入成功")
        return True
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False


def test_client_creation():
    """测试客户端创建"""
    print("\n2. 测试客户端创建...")
    try:
        from mnemos_sdk import MnemosClient

        client = MnemosClient(
            base_url="http://localhost:8000",
            timeout=30.0,
            max_retries=3
        )
        print(f"   ✓ 客户端创建成功")
        print(f"     - base_url: {client.base_url}")
        print(f"     - timeout: {client.timeout}")
        print(f"     - max_retries: {client.max_retries}")
        return True
    except Exception as e:
        print(f"   ✗ 客户端创建失败: {e}")
        return False


def test_data_validation():
    """测试数据验证"""
    print("\n3. 测试数据验证...")
    try:
        from mnemos_sdk.types import WriteRequest, RecallRequest

        # 测试有效请求
        write_req = WriteRequest(
            tenant_id="test",
            user_id="user1",
            content={"text": "hello"}
        )
        print(f"   ✓ WriteRequest 验证通过")

        recall_req = RecallRequest(
            tenant_id="test",
            user_id="user1",
            query="test query"
        )
        print(f"   ✓ RecallRequest 验证通过")

        # 测试无效请求
        try:
            WriteRequest(
                tenant_id="",  # 空字符串应该失败
                user_id="user1",
                content={"text": "hello"}
            )
            print(f"   ✗ 验证失败：应该拒绝空 tenant_id")
            return False
        except Exception:
            print(f"   ✓ 正确拒绝了无效输入")

        return True
    except Exception as e:
        print(f"   ✗ 数据验证测试失败: {e}")
        return False


def test_exception_hierarchy():
    """测试异常层次"""
    print("\n4. 测试异常层次...")
    try:
        from mnemos_sdk import (
            MnemosError,
            MnemosConnectionError,
            MnemosAPIError,
        )

        # 测试继承关系
        assert issubclass(MnemosConnectionError, MnemosError)
        assert issubclass(MnemosAPIError, MnemosError)
        print(f"   ✓ 异常层次结构正确")

        # 测试异常创建
        error = MnemosAPIError(
            message="Test error",
            status_code=500,
            response_body={"detail": "error"}
        )
        assert error.status_code == 500
        print(f"   ✓ 异常对象创建成功")

        return True
    except Exception as e:
        print(f"   ✗ 异常层次测试失败: {e}")
        return False


def test_context_manager():
    """测试上下文管理器"""
    print("\n5. 测试上下文管理器...")
    try:
        from mnemos_sdk import MnemosClient

        # 同步模式
        with MnemosClient(base_url="http://localhost:8000") as client:
            assert client is not None
        print(f"   ✓ 同步上下文管理器工作正常")

        return True
    except Exception as e:
        print(f"   ✗ 上下文管理器测试失败: {e}")
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("Mnemos SDK 功能验证")
    print("=" * 60)

    results = []
    results.append(test_import())
    results.append(test_client_creation())
    results.append(test_data_validation())
    results.append(test_exception_hierarchy())
    results.append(test_context_manager())

    print("\n" + "=" * 60)
    print(f"测试结果: {sum(results)}/{len(results)} 通过")
    print("=" * 60)

    if all(results):
        print("\n✅ 所有验证测试通过！SDK 已经可以使用。")
        return 0
    else:
        print("\n❌ 部分验证测试失败，请检查日志。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
