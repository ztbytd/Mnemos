"""EmbeddingService 单元测试"""

import pytest
from unittest.mock import Mock, patch, AsyncMock

from mnemos.utils.embedding import (
    EmbeddingCache,
    EmbeddingService,
    capture_embedding_metrics,
)


class TestEmbeddingCache:
    """EmbeddingCache 单元测试"""

    def test_cache_get_set(self):
        """测试缓存的 get/set 操作"""
        cache = EmbeddingCache()
        text = "hello world"
        model = "text-embedding-3-small"
        embedding = [0.1, 0.2, 0.3]

        # 初始状态应该为空
        assert cache.get(text, model) is None

        # 设置缓存
        cache.set(text, model, embedding)
        assert cache.get(text, model) == embedding

    def test_cache_key_generation(self):
        """测试缓存键生成的一致性"""
        cache = EmbeddingCache()
        text = "test"
        model = "model-1"
        embedding = [1.0, 2.0]

        cache.set(text, model, embedding)
        # 多次获取应该返回相同的值
        assert cache.get(text, model) == embedding
        assert cache.get(text, model) == embedding

    def test_cache_different_models(self):
        """测试不同模型使用不同的缓存键"""
        cache = EmbeddingCache()
        text = "test"
        embedding1 = [1.0, 2.0]
        embedding2 = [3.0, 4.0]

        cache.set(text, "model-1", embedding1)
        cache.set(text, "model-2", embedding2)

        assert cache.get(text, "model-1") == embedding1
        assert cache.get(text, "model-2") == embedding2

    def test_cache_clear(self):
        """测试清空缓存"""
        cache = EmbeddingCache()
        cache.set("text1", "model", [1.0])
        cache.set("text2", "model", [2.0])

        assert cache.size() == 2

        cache.clear()
        assert cache.size() == 0
        assert cache.get("text1", "model") is None


class TestEmbeddingService:
    """EmbeddingService 单元测试"""

    @pytest.fixture
    def mock_openai_response(self):
        """模拟 OpenAI API 响应"""
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]
        return mock_response

    @pytest.fixture
    def service(self):
        """创建测试用 EmbeddingService"""
        return EmbeddingService(
            api_key="test-key",
            base_url="http://test.com",
            model="test-model",
            enable_cache=True,
        )

    def test_initialization(self, service):
        """测试服务初始化"""
        assert service.model == "test-model"
        assert service.enable_cache is True
        assert service.cache is not None

    def test_generate_embedding_success(self, service, mock_openai_response):
        """测试单条向量生成成功"""
        with patch.object(
            service.client.embeddings, "create", return_value=mock_openai_response
        ):
            embedding = service.generate_embedding("test text")
            assert embedding == [0.1, 0.2, 0.3]

    def test_generate_embedding_with_configured_dimensions(self, mock_openai_response):
        service = EmbeddingService(
            api_key="test-key",
            base_url="http://test.com",
            model="text-embedding-3-large",
            dimensions=3,
            enable_cache=False,
        )

        with patch.object(
            service.client.embeddings, "create", return_value=mock_openai_response
        ) as mock_create:
            service.generate_embedding("test text")

        mock_create.assert_called_once_with(
            model="text-embedding-3-large",
            input="test text",
            dimensions=3,
        )

    def test_generate_embedding_rejects_wrong_dimensions(self):
        service = EmbeddingService(
            api_key="test-key",
            base_url="http://test.com",
            model="text-embedding-3-large",
            dimensions=3,
            enable_cache=False,
        )
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2])]

        with patch.object(
            service.client.embeddings, "create", return_value=mock_response
        ):
            with pytest.raises(ValueError, match="Embedding 维度不匹配"):
                service.generate_embedding("test text")

    def test_generate_embedding_with_cache(self, service, mock_openai_response):
        """测试缓存命中"""
        with patch.object(
            service.client.embeddings, "create", return_value=mock_openai_response
        ) as mock_create:
            # 第一次调用,应该调用 API
            embedding1 = service.generate_embedding("test text")
            assert mock_create.call_count == 1

            # 第二次调用,应该从缓存读取
            embedding2 = service.generate_embedding("test text")
            assert mock_create.call_count == 1  # 没有新的调用
            assert embedding1 == embedding2

    def test_generate_embedding_without_cache(self, mock_openai_response):
        """测试禁用缓存"""
        service = EmbeddingService(
            api_key="test-key",
            base_url="http://test.com",
            model="test-model",
            enable_cache=False,
        )

        with patch.object(
            service.client.embeddings, "create", return_value=mock_openai_response
        ) as mock_create:
            # 两次调用都应该调用 API
            service.generate_embedding("test text")
            service.generate_embedding("test text")
            assert mock_create.call_count == 2

    @pytest.mark.asyncio
    async def test_generate_embedding_async_success(
        self, service, mock_openai_response
    ):
        """测试异步单条向量生成成功"""
        with patch.object(
            service.async_client.embeddings,
            "create",
            return_value=mock_openai_response,
        ):
            embedding = await service.generate_embedding_async("test text")
            assert embedding == [0.1, 0.2, 0.3]

    def test_generate_embeddings_batch_all_uncached(self, service):
        """测试批量生成(所有文本未缓存)"""
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1, 0.2]),
            Mock(embedding=[0.3, 0.4]),
            Mock(embedding=[0.5, 0.6]),
        ]

        texts = ["text1", "text2", "text3"]

        with patch.object(
            service.client.embeddings, "create", return_value=mock_response
        ) as mock_create:
            embeddings = service.generate_embeddings_batch(texts)

            assert len(embeddings) == 3
            assert embeddings[0] == [0.1, 0.2]
            assert embeddings[1] == [0.3, 0.4]
            assert embeddings[2] == [0.5, 0.6]
            assert mock_create.call_count == 1

    def test_batch_metrics_count_only_external_provider_work(self, service):
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1, 0.2]),
            Mock(embedding=[0.3, 0.4]),
        ]

        with patch.object(
            service.client.embeddings,
            "create",
            return_value=mock_response,
        ):
            with capture_embedding_metrics() as metrics:
                service.generate_embeddings_batch(["text1", "text2"])

        assert metrics.request_count == 1
        assert metrics.text_count == 2
        assert metrics.duration_ms >= 0

        with capture_embedding_metrics() as cached_metrics:
            service.generate_embeddings_batch(["text1", "text2"])

        assert cached_metrics.request_count == 0
        assert cached_metrics.text_count == 0

    def test_generate_embeddings_batch_partial_cached(self, service):
        """测试批量生成(部分文本已缓存)"""
        # 预先缓存一条
        service.cache.set("text1", service.model, [0.1, 0.2])

        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.3, 0.4]),
            Mock(embedding=[0.5, 0.6]),
        ]

        texts = ["text1", "text2", "text3"]

        with patch.object(
            service.client.embeddings, "create", return_value=mock_response
        ):
            embeddings = service.generate_embeddings_batch(texts)

            assert len(embeddings) == 3
            assert embeddings[0] == [0.1, 0.2]  # 来自缓存
            assert embeddings[1] == [0.3, 0.4]
            assert embeddings[2] == [0.5, 0.6]

    def test_generate_embeddings_batch_all_cached(self, service):
        """测试批量生成(所有文本已缓存)"""
        # 预先缓存所有文本
        service.cache.set("text1", service.model, [0.1, 0.2])
        service.cache.set("text2", service.model, [0.3, 0.4])

        texts = ["text1", "text2"]

        with patch.object(
            service.client.embeddings, "create"
        ) as mock_create:
            embeddings = service.generate_embeddings_batch(texts)

            assert len(embeddings) == 2
            assert embeddings[0] == [0.1, 0.2]
            assert embeddings[1] == [0.3, 0.4]
            assert mock_create.call_count == 0  # 不应该调用 API

    def test_generate_embeddings_batch_empty_list(self, service):
        """测试批量生成空列表"""
        embeddings = service.generate_embeddings_batch([])
        assert embeddings == []

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_async(self, service):
        """测试异步批量生成"""
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1, 0.2]),
            Mock(embedding=[0.3, 0.4]),
        ]

        texts = ["text1", "text2"]

        with patch.object(
            service.async_client.embeddings, "create", return_value=mock_response
        ):
            embeddings = await service.generate_embeddings_batch_async(texts)

            assert len(embeddings) == 2
            assert embeddings[0] == [0.1, 0.2]
            assert embeddings[1] == [0.3, 0.4]

    def test_clear_cache(self, service):
        """测试清空缓存"""
        service.cache.set("text1", service.model, [1.0])
        assert service.get_cache_size() == 1

        service.clear_cache()
        assert service.get_cache_size() == 0

    def test_get_cache_size(self, service):
        """测试获取缓存大小"""
        assert service.get_cache_size() == 0

        service.cache.set("text1", service.model, [1.0])
        assert service.get_cache_size() == 1

        service.cache.set("text2", service.model, [2.0])
        assert service.get_cache_size() == 2

    def test_generate_embedding_with_retry(self, service):
        """测试重试机制"""
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]

        with patch.object(
            service.client.embeddings, "create"
        ) as mock_create:
            # 前两次失败,第三次成功
            mock_create.side_effect = [
                Exception("API Error"),
                Exception("API Error"),
                mock_response,
            ]

            embedding = service.generate_embedding("test text")
            assert embedding == [0.1, 0.2, 0.3]
            assert mock_create.call_count == 3

    def test_generate_embedding_retry_exhausted(self, service):
        """测试重试耗尽后抛出异常"""
        with patch.object(
            service.client.embeddings, "create"
        ) as mock_create:
            mock_create.side_effect = Exception("API Error")

            with pytest.raises(Exception, match="API Error"):
                service.generate_embedding("test text")

            # 应该重试 3 次
            assert mock_create.call_count == 3
