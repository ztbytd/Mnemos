"""异步模式示例"""

import asyncio
from mnemos_sdk import MnemosClient


async def basic_async_example():
    """基础异步示例"""
    print("=== 异步模式示例 ===\n")

    # 使用 async with 自动管理连接
    async with MnemosClient(base_url="http://localhost:8000") as client:
        # 异步写入
        print("1. 异步写入:")
        response = await client.awrite(
            tenant_id="async_app",
            user_id="bob",
            content={"role": "user", "text": "我喜欢异步编程"}
        )
        print(f"  ✓ 写入成功: {response.event_id}")

        # 等待抽取
        await asyncio.sleep(2)

        # 异步召回
        print("\n2. 异步召回:")
        memories = await client.arecall(
            tenant_id="async_app",
            user_id="bob",
            query="用户喜欢什么？"
        )
        print(f"  召回 {memories.total} 条记忆")
        for memory in memories.memories:
            print(f"  - {memory.content}")


async def concurrent_writes_example():
    """并发写入示例"""
    print("\n=== 并发写入示例 ===\n")

    async with MnemosClient(base_url="http://localhost:8000") as client:
        # 准备批量数据
        events = [
            f"这是第 {i} 条测试消息"
            for i in range(1, 11)
        ]

        # 并发写入
        print("并发写入 10 条消息...")
        tasks = [
            client.awrite(
                tenant_id="batch_app",
                user_id=f"user_{i}",
                content={"text": text}
            )
            for i, text in enumerate(events, 1)
        ]

        results = await asyncio.gather(*tasks)
        print(f"✓ 完成 {len(results)} 条写入")

        # 显示结果
        for i, result in enumerate(results, 1):
            print(f"  [{i}] {result.event_id[:16]}... - {result.status}")


async def rate_limited_example():
    """限流并发示例"""
    print("\n=== 限流并发示例 ===\n")

    from asyncio import Semaphore

    async def rate_limited_write(client, semaphore, tenant_id, user_id, content):
        """带限流的写入"""
        async with semaphore:
            return await client.awrite(
                tenant_id=tenant_id,
                user_id=user_id,
                content=content
            )

    async with MnemosClient(base_url="http://localhost:8000") as client:
        # 限制并发数为 5
        semaphore = Semaphore(5)

        print("限流并发写入 (最多 5 个并发)...")
        tasks = [
            rate_limited_write(
                client,
                semaphore,
                tenant_id="rate_limited_app",
                user_id=f"user_{i}",
                content={"text": f"限流消息 {i}"}
            )
            for i in range(1, 21)
        ]

        results = await asyncio.gather(*tasks)
        print(f"✓ 完成 {len(results)} 条限流写入")


async def error_handling_example():
    """异步错误处理示例"""
    print("\n=== 异步错误处理示例 ===\n")

    from mnemos_sdk import (
        MnemosError,
        MnemosConnectionError,
        MnemosTimeoutError,
        MnemosAPIError,
    )

    async with MnemosClient(base_url="http://localhost:8000", timeout=5.0) as client:
        try:
            # 尝试写入
            await client.awrite(
                tenant_id="error_app",
                user_id="test_user",
                content={"text": "测试错误处理"}
            )
            print("✓ 写入成功")

        except MnemosConnectionError as e:
            print(f"✗ 连接错误: {e}")
        except MnemosTimeoutError as e:
            print(f"✗ 超时错误: {e}")
        except MnemosAPIError as e:
            print(f"✗ API 错误 ({e.status_code}): {e}")
        except MnemosError as e:
            print(f"✗ 其他错误: {e}")


async def main():
    """主函数"""
    await basic_async_example()
    await concurrent_writes_example()
    await rate_limited_example()
    await error_handling_example()

    print("\n=== 所有异步示例完成 ===")


if __name__ == "__main__":
    asyncio.run(main())
