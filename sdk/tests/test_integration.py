"""SDK 集成测试（需要真实的 API 服务运行）

运行这些测试前，请确保：
1. API 服务已启动（默认端口 8000）
2. 数据库和 Redis 已配置
3. 设置环境变量 MNEMOS_API_URL（可选）

运行方式:
    pytest tests/test_integration.py -m integration
"""

import os
import uuid
import pytest
from datetime import datetime, timedelta

from mnemos_sdk import MnemosClient
from mnemos_sdk.exceptions import MnemosAPIError, MnemosValidationError


# 从环境变量获取 API URL
API_URL = os.getenv("MNEMOS_API_URL", "http://localhost:8000")


@pytest.fixture
def client():
    """创建集成测试客户端"""
    return MnemosClient(base_url=API_URL, timeout=10.0)


@pytest.fixture
def test_tenant_id():
    """生成唯一的测试租户 ID"""
    return f"test-tenant-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def test_user_id():
    """生成唯一的测试用户 ID"""
    return f"test-user-{uuid.uuid4().hex[:8]}"


@pytest.mark.integration
class TestIntegrationWrite:
    """集成测试：写入功能"""

    def test_write_simple_message(self, client, test_tenant_id, test_user_id):
        """测试写入简单消息"""
        response = client.write(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            content={"role": "user", "text": "我喜欢吃苹果"},
        )

        assert response.event_id is not None
        assert response.status == "accepted"
        assert isinstance(response.extraction_queued, bool)

    def test_write_with_event_id(self, client, test_tenant_id, test_user_id):
        """测试带幂等键的写入"""
        event_id = str(uuid.uuid4())

        # 第一次写入
        response1 = client.write(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            event_id=event_id,
            content={"text": "幂等性测试"},
        )

        # 第二次写入相同 event_id（应该返回相同结果或被拒绝）
        response2 = client.write(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            event_id=event_id,
            content={"text": "幂等性测试"},
        )

        assert response1.event_id == response2.event_id

    def test_write_with_session(self, client, test_tenant_id, test_user_id):
        """测试带会话 ID 的写入"""
        session_id = f"session-{uuid.uuid4().hex[:8]}"

        response = client.write(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            session_id=session_id,
            content={"text": "会话测试"},
        )

        assert response.event_id is not None

    def test_write_with_metadata(self, client, test_tenant_id, test_user_id):
        """测试带元数据的写入"""
        response = client.write(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            content={"text": "元数据测试"},
            metadata={"source": "integration_test", "version": "1.0"},
        )

        assert response.event_id is not None

    def test_write_multiple_events(self, client, test_tenant_id, test_user_id):
        """测试批量写入"""
        events = [
            "我喜欢吃苹果",
            "我对香蕉过敏",
            "我每天早上8点吃早餐",
            "我的生日是1990年1月1日",
        ]

        for text in events:
            response = client.write(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": text},
            )
            assert response.event_id is not None

    def test_write_invalid_data(self, client, test_tenant_id, test_user_id):
        """测试写入无效数据"""
        with pytest.raises(Exception):  # 应该抛出验证错误
            client.write(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={},  # 空内容
            )


@pytest.mark.integration
class TestIntegrationRecall:
    """集成测试：召回功能"""

    @pytest.fixture(autouse=True)
    def setup_test_data(self, client, test_tenant_id, test_user_id):
        """为每个测试准备数据"""
        # 写入一些测试数据
        test_events = [
            "我最喜欢的水果是苹果",
            "我对花生过敏",
            "我住在北京",
            "我是一名软件工程师",
            "我喜欢在周末爬山",
        ]

        for text in test_events:
            client.write(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": text},
            )

        # 等待一下让抽取完成（实际应用中可以通过回调或轮询）
        import time
        time.sleep(2)

    def test_recall_basic(self, client, test_tenant_id, test_user_id):
        """测试基础召回"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="用户喜欢什么水果？",
        )

        assert response.total >= 0
        assert isinstance(response.memories, list)
        assert response.retrieval_strategy is not None

    def test_recall_with_limit(self, client, test_tenant_id, test_user_id):
        """测试限制返回数量"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="告诉我关于用户的信息",
            limit=3,
        )

        assert len(response.memories) <= 3

    def test_recall_with_confidence_threshold(self, client, test_tenant_id, test_user_id):
        """测试置信度过滤"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="用户的信息",
            min_confidence=0.8,
        )

        # 所有返回的记忆置信度应该 >= 0.8
        for memory in response.memories:
            assert memory.confidence >= 0.8

    def test_recall_with_intent(self, client, test_tenant_id, test_user_id):
        """测试指定意图召回"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="用户的职业是什么？",
            intent="task",
        )

        assert response.total >= 0

    def test_recall_no_results(self, client, test_tenant_id, test_user_id):
        """测试无结果的召回"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="完全不相关的随机内容xyz123abc",
            min_confidence=0.9,
        )

        # 可能返回空结果
        assert response.total >= 0

    def test_recall_memory_structure(self, client, test_tenant_id, test_user_id):
        """测试返回记忆的数据结构"""
        response = client.recall(
            tenant_id=test_tenant_id,
            user_id=test_user_id,
            query="用户信息",
        )

        if response.memories:
            memory = response.memories[0]
            # 验证必需字段
            assert memory.memory_id is not None
            assert memory.content is not None
            assert memory.memory_type in ["fact", "preference", "event", "profile", "goal"]
            assert 0.0 <= memory.confidence <= 1.0
            assert memory.source_ref is not None
            assert memory.valid_period is not None


@pytest.mark.integration
class TestIntegrationHealth:
    """集成测试：健康检查"""

    def test_health_check(self, client):
        """测试健康检查"""
        response = client.health()

        assert "status" in response
        # API 应该返回健康状态
        assert response["status"] in ["healthy", "degraded", "unhealthy"]


@pytest.mark.integration
class TestIntegrationAsync:
    """集成测试：异步模式"""

    @pytest.mark.asyncio
    async def test_async_write(self, test_tenant_id, test_user_id):
        """测试异步写入"""
        async with MnemosClient(base_url=API_URL) as client:
            response = await client.awrite(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": "异步写入测试"},
            )

            assert response.event_id is not None

    @pytest.mark.asyncio
    async def test_async_recall(self, test_tenant_id, test_user_id):
        """测试异步召回"""
        async with MnemosClient(base_url=API_URL) as client:
            # 先写入数据
            await client.awrite(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": "我喜欢编程"},
            )

            # 召回
            import asyncio
            await asyncio.sleep(2)  # 等待抽取

            response = await client.arecall(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                query="用户喜欢什么？",
            )

            assert response.total >= 0

    @pytest.mark.asyncio
    async def test_async_health(self):
        """测试异步健康检查"""
        async with MnemosClient(base_url=API_URL) as client:
            response = await client.ahealth()
            assert "status" in response

    @pytest.mark.asyncio
    async def test_concurrent_writes(self, test_tenant_id, test_user_id):
        """测试并发写入"""
        import asyncio

        async with MnemosClient(base_url=API_URL) as client:
            tasks = [
                client.awrite(
                    tenant_id=test_tenant_id,
                    user_id=f"{test_user_id}-{i}",
                    content={"text": f"并发测试消息 {i}"},
                )
                for i in range(10)
            ]

            results = await asyncio.gather(*tasks)
            assert len(results) == 10
            assert all(r.event_id is not None for r in results)


@pytest.mark.integration
class TestIntegrationEndToEnd:
    """集成测试：端到端场景"""

    def test_write_and_recall_flow(self, client, test_tenant_id, test_user_id):
        """测试完整的写入-召回流程"""
        # 1. 写入用户信息
        events = [
            "我叫张三",
            "我今年25岁",
            "我是一名产品经理",
            "我住在上海",
            "我喜欢跑步和阅读",
        ]

        for text in events:
            response = client.write(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": text},
            )
            assert response.status == "accepted"

        # 2. 等待抽取完成
        import time
        time.sleep(3)

        # 3. 召回用户信息
        queries = [
            "用户叫什么名字？",
            "用户多大了？",
            "用户的职业是什么？",
            "用户住在哪里？",
            "用户有什么爱好？",
        ]

        for query in queries:
            response = client.recall(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                query=query,
            )
            # 每个查询应该至少能召回一些相关信息
            print(f"\n查询: {query}")
            print(f"召回数量: {response.total}")
            for memory in response.memories[:3]:
                print(f"  - {memory.content} (置信度: {memory.confidence:.2f})")

    def test_context_manager_usage(self, test_tenant_id, test_user_id):
        """测试上下文管理器的使用"""
        with MnemosClient(base_url=API_URL) as client:
            # 写入
            write_response = client.write(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                content={"text": "上下文管理器测试"},
            )
            assert write_response.event_id is not None

            # 召回
            recall_response = client.recall(
                tenant_id=test_tenant_id,
                user_id=test_user_id,
                query="测试",
            )
            assert recall_response.total >= 0
        # 连接应该自动关闭
