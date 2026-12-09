"""错误处理示例"""

from mnemos_sdk import (
    MnemosClient,
    MnemosError,
    MnemosConnectionError,
    MnemosAPIError,
    MnemosValidationError,
    MnemosTimeoutError,
)
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def safe_write(client, tenant_id, user_id, content):
    """安全的写入操作（带错误处理）"""
    try:
        response = client.write(
            tenant_id=tenant_id,
            user_id=user_id,
            content=content
        )
        logger.info(f"写入成功: {response.event_id}")
        return response

    except MnemosValidationError as e:
        logger.error(f"输入验证失败: {e}")
        # 可以返回默认值或重新抛出
        return None

    except MnemosConnectionError as e:
        logger.error(f"连接失败: {e}")
        # 可以尝试重连或降级处理
        return None

    except MnemosTimeoutError as e:
        logger.error(f"请求超时: {e}")
        # 可以重试或记录失败
        return None

    except MnemosAPIError as e:
        logger.error(f"API 错误 (状态码: {e.status_code}): {e}")
        if e.status_code == 429:
            logger.warning("请求频率过高，需要限流")
        elif e.status_code >= 500:
            logger.error("服务器错误，可能需要重试")
        return None

    except MnemosError as e:
        logger.error(f"其他错误: {e}")
        return None


def safe_recall(client, tenant_id, user_id, query):
    """安全的召回操作（带错误处理）"""
    try:
        response = client.recall(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query
        )
        logger.info(f"召回成功: {response.total} 条记忆")
        return response

    except MnemosError as e:
        logger.error(f"召回失败: {e}")
        # 返回空结果而不是崩溃
        from mnemos_sdk.types import RecallResponse
        return RecallResponse(
            memories=[],
            total=0,
            retrieval_strategy="error_fallback"
        )


def main():
    """主函数"""
    print("=== 错误处理示例 ===\n")

    # 创建客户端
    client = MnemosClient(
        base_url="http://localhost:8000",
        timeout=10.0,
        max_retries=3
    )

    # 测试正常操作
    print("1. 正常操作:")
    result = safe_write(
        client,
        tenant_id="error_demo",
        user_id="user1",
        content={"text": "正常消息"}
    )
    if result:
        print(f"  ✓ 写入成功: {result.event_id}")
    else:
        print("  ✗ 写入失败")

    # 测试验证错误
    print("\n2. 测试验证错误:")
    result = safe_write(
        client,
        tenant_id="",  # 空字符串应该失败
        user_id="user1",
        content={"text": "测试"}
    )
    if result:
        print(f"  ✓ 写入成功")
    else:
        print("  ✗ 写入失败（预期行为）")

    # 测试连接错误
    print("\n3. 测试连接错误:")
    bad_client = MnemosClient(base_url="http://invalid-host:9999")
    result = safe_write(
        bad_client,
        tenant_id="error_demo",
        user_id="user1",
        content={"text": "测试"}
    )
    if result:
        print(f"  ✓ 写入成功")
    else:
        print("  ✗ 连接失败（预期行为）")

    # 测试召回错误处理
    print("\n4. 测试召回错误处理:")
    response = safe_recall(
        bad_client,
        tenant_id="error_demo",
        user_id="user1",
        query="测试查询"
    )
    print(f"  召回结果: {response.total} 条 (降级处理)")

    print("\n=== 示例完成 ===")


if __name__ == "__main__":
    main()
