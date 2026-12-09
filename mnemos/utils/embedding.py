"""Embedding 向量化服务

提供文本向量化能力:
- 单条/批量向量化
- 缓存机制 (避免重复计算)
- OpenAI Embedding API 集成
"""

import hashlib
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, List, Optional, Dict
import logging

from openai import OpenAI, AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from mnemos.config.settings import settings
from mnemos.utils.model_usage import record_model_usage
from mnemos.utils.openai_compat import get_openai_default_headers
from mnemos.utils.performance_metrics import accumulate_request_metrics

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingCallMetrics:
    """External embedding work observed inside one logical operation."""

    duration_ms: float = 0.0
    request_count: int = 0
    text_count: int = 0


_embedding_metrics: ContextVar[EmbeddingCallMetrics | None] = ContextVar(
    "embedding_call_metrics",
    default=None,
)


@contextmanager
def capture_embedding_metrics() -> Iterator[EmbeddingCallMetrics]:
    """Capture actual provider calls without counting cache-only batches."""
    metrics = EmbeddingCallMetrics()
    token = _embedding_metrics.set(metrics)
    try:
        yield metrics
    finally:
        _embedding_metrics.reset(token)


def _record_external_embedding_call(started_at: float, text_count: int) -> None:
    duration_ms = (time.perf_counter() - started_at) * 1000
    metrics = _embedding_metrics.get()
    if metrics is not None:
        metrics.duration_ms += duration_ms
        metrics.request_count += 1
        metrics.text_count += text_count
    accumulate_request_metrics(
        embedding_ms=duration_ms,
        embedding_request_count=1,
        embedding_text_count=text_count,
    )


class EmbeddingCache:
    """简单的内存缓存实现

    注意: MVP 阶段使用内存缓存,生产环境建议使用 Redis
    """

    def __init__(self):
        self._cache: Dict[str, List[float]] = {}

    def _get_cache_key(self, text: str, model: str) -> str:
        """生成缓存键 (使用 SHA256 哈希)"""
        content = f"{model}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(self, text: str, model: str) -> Optional[List[float]]:
        """从缓存获取向量"""
        key = self._get_cache_key(text, model)
        return self._cache.get(key)

    def set(self, text: str, model: str, embedding: List[float]) -> None:
        """设置缓存"""
        key = self._get_cache_key(text, model)
        self._cache[key] = embedding

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()

    def size(self) -> int:
        """返回缓存大小"""
        return len(self._cache)


class EmbeddingService:
    """向量化服务

    设计原则:
    - 支持同步和异步调用
    - 批量处理提高效率
    - 缓存机制避免重复计算
    - 自动重试机制
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        enable_cache: bool = True,
    ):
        """初始化向量化服务

        Args:
            api_key: OpenAI API Key (默认从配置读取)
            base_url: OpenAI API Base URL (默认从配置读取)
            model: Embedding 模型名称 (默认从配置读取)
            dimensions: 输出维度；默认模型使用全局配置，显式测试模型可省略
            enable_cache: 是否启用缓存
        """
        configured_model, configured_base_url, configured_api_key = settings.model_provider("embedding")
        self.api_key = api_key or configured_api_key
        self.base_url = base_url or configured_base_url
        self.model = model or configured_model
        self.dimensions = dimensions
        if self.dimensions is None and self.model == settings.embedding_model:
            self.dimensions = settings.embedding_dimensions
        self.enable_cache = enable_cache

        # 初始化 OpenAI 客户端
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
            default_headers=get_openai_default_headers(),
        )
        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries,
            default_headers=get_openai_default_headers(),
        )

        # 初始化缓存
        self.cache = EmbeddingCache() if enable_cache else None

        logger.info(
            f"EmbeddingService initialized with model={self.model}, "
            f"dimensions={self.dimensions}, "
            f"cache_enabled={enable_cache}"
        )

    def _request_dimensions(self) -> Dict[str, int]:
        """仅在配置了固定维度时向 Embeddings API 传参。"""
        return {"dimensions": self.dimensions} if self.dimensions is not None else {}

    def _validate_dimensions(self, embedding: List[float]) -> None:
        """在写入 pgvector 前尽早暴露模型与数据库维度不一致。"""
        if self.dimensions is not None and len(embedding) != self.dimensions:
            raise ValueError(
                f"Embedding 维度不匹配: 期望 {self.dimensions}, 实际 {len(embedding)}"
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def generate_embedding(self, text: str) -> List[float]:
        """生成单条文本的向量表示 (同步)

        Args:
            text: 输入文本

        Returns:
            List[float]: 向量表示
        """
        # 检查缓存
        if self.cache:
            cached = self.cache.get(text, self.model)
            if cached:
                logger.debug(f"Cache hit for text: {text[:50]}...")
                return cached

        # 调用 OpenAI API
        provider_started_at = time.perf_counter()
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
                **self._request_dimensions(),
            )
            usage = getattr(response, "usage", None)
            record_model_usage(
                kind="embedding",
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
            )
            embedding = response.data[0].embedding
            self._validate_dimensions(embedding)

            # 写入缓存
            if self.cache:
                self.cache.set(text, self.model, embedding)

            logger.debug(f"Generated embedding for text: {text[:50]}...")
            return embedding

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
        finally:
            _record_external_embedding_call(provider_started_at, 1)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate_embedding_async(self, text: str) -> List[float]:
        """生成单条文本的向量表示 (异步)

        Args:
            text: 输入文本

        Returns:
            List[float]: 向量表示
        """
        # 检查缓存
        if self.cache:
            cached = self.cache.get(text, self.model)
            if cached:
                logger.debug(f"Cache hit for text: {text[:50]}...")
                return cached

        # 调用 OpenAI API
        provider_started_at = time.perf_counter()
        try:
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=text,
                **self._request_dimensions(),
            )
            usage = getattr(response, "usage", None)
            record_model_usage(
                kind="embedding",
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
            )
            embedding = response.data[0].embedding
            self._validate_dimensions(embedding)

            # 写入缓存
            if self.cache:
                self.cache.set(text, self.model, embedding)

            logger.debug(f"Generated embedding for text: {text[:50]}...")
            return embedding

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
        finally:
            _record_external_embedding_call(provider_started_at, 1)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成向量表示 (同步)

        Args:
            texts: 输入文本列表

        Returns:
            List[List[float]]: 向量表示列表
        """
        if not texts:
            return []

        # 检查缓存,分离已缓存和未缓存的文本
        embeddings: List[Optional[List[float]]] = [None] * len(texts)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            if self.cache:
                cached = self.cache.get(text, self.model)
                if cached:
                    embeddings[i] = cached
                    continue
            uncached_indices.append(i)
            uncached_texts.append(text)

        # 如果所有文本都已缓存,直接返回
        if not uncached_texts:
            logger.debug(f"All {len(texts)} texts found in cache")
            return [e for e in embeddings if e is not None]  # type: ignore

        # 批量调用 OpenAI API
        provider_started_at = time.perf_counter()
        try:
            logger.debug(f"Generating embeddings for {len(uncached_texts)} texts")
            response = self.client.embeddings.create(
                model=self.model,
                input=uncached_texts,
                **self._request_dimensions(),
            )
            usage = getattr(response, "usage", None)
            record_model_usage(
                kind="embedding",
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
            )

            # 填充结果
            for i, data in enumerate(response.data):
                idx = uncached_indices[i]
                embedding = data.embedding
                self._validate_dimensions(embedding)
                embeddings[idx] = embedding

                # 写入缓存
                if self.cache:
                    self.cache.set(uncached_texts[i], self.model, embedding)

            logger.info(
                f"Generated {len(uncached_texts)} embeddings, "
                f"{len(texts) - len(uncached_texts)} from cache"
            )
            return [e for e in embeddings if e is not None]  # type: ignore

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise
        finally:
            _record_external_embedding_call(
                provider_started_at,
                len(uncached_texts),
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate_embeddings_batch_async(
        self, texts: List[str]
    ) -> List[List[float]]:
        """批量生成向量表示 (异步)

        Args:
            texts: 输入文本列表

        Returns:
            List[List[float]]: 向量表示列表
        """
        if not texts:
            return []

        # 检查缓存,分离已缓存和未缓存的文本
        embeddings: List[Optional[List[float]]] = [None] * len(texts)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            if self.cache:
                cached = self.cache.get(text, self.model)
                if cached:
                    embeddings[i] = cached
                    continue
            uncached_indices.append(i)
            uncached_texts.append(text)

        # 如果所有文本都已缓存,直接返回
        if not uncached_texts:
            logger.debug(f"All {len(texts)} texts found in cache")
            return [e for e in embeddings if e is not None]  # type: ignore

        # 批量调用 OpenAI API
        provider_started_at = time.perf_counter()
        try:
            logger.debug(f"Generating embeddings for {len(uncached_texts)} texts")
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=uncached_texts,
                **self._request_dimensions(),
            )
            usage = getattr(response, "usage", None)
            record_model_usage(
                kind="embedding",
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
            )

            # 填充结果
            for i, data in enumerate(response.data):
                idx = uncached_indices[i]
                embedding = data.embedding
                self._validate_dimensions(embedding)
                embeddings[idx] = embedding

                # 写入缓存
                if self.cache:
                    self.cache.set(uncached_texts[i], self.model, embedding)

            logger.info(
                f"Generated {len(uncached_texts)} embeddings, "
                f"{len(texts) - len(uncached_texts)} from cache"
            )
            return [e for e in embeddings if e is not None]  # type: ignore

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise
        finally:
            _record_external_embedding_call(
                provider_started_at,
                len(uncached_texts),
            )

    def clear_cache(self) -> None:
        """清空缓存"""
        if self.cache:
            self.cache.clear()
            logger.info("Embedding cache cleared")

    def get_cache_size(self) -> int:
        """获取缓存大小"""
        return self.cache.size() if self.cache else 0


# 全局单例实例
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """获取全局 EmbeddingService 单例"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
