"""记忆重排序器 - 融合多路召回结果

使用 RRF (Reciprocal Rank Fusion) 算法融合多路召回结果
"""

from typing import List, Dict, Tuple, Optional
import logging

from mnemos.storage.models import StructuredMemory

logger = logging.getLogger(__name__)


class MemoryReranker:
    """记忆重排序器

    设计原则:
    - 使用 RRF 算法融合多路召回结果
    - 支持加权融合 (不同召回器权重不同)
    - 去重 (同一记忆在多路召回中可能重复)
    """

    def __init__(self, k: int = 60):
        """初始化重排序器

        Args:
            k: RRF 算法的 k 参数 (默认 60)
        """
        self.k = k

    def rerank_rrf(
        self,
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]],
        weights: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """使用 RRF (Reciprocal Rank Fusion) 算法重排序

        RRF 公式: score(d) = Σ (weight_i / (k + rank_i))

        Args:
            retrieval_results: 多路召回结果
                格式: {"semantic": [(memory, score), ...], "keyword": [...], ...}
            weights: 各路召回的权重 (默认均等权重)
                格式: {"semantic": 1.0, "keyword": 0.8, ...}

        Returns:
            List[Tuple[StructuredMemory, float]]: 重排序后的 (记忆, RRF分数) 列表
        """
        # 默认权重 (均等)
        if weights is None:
            weights = {key: 1.0 for key in retrieval_results.keys()}

        # 记录每个记忆的 RRF 分数
        memory_scores: Dict[int, float] = {}  # memory_id -> rrf_score
        memory_objects: Dict[int, StructuredMemory] = {}  # memory_id -> memory

        # 遍历每路召回结果
        for retrieval_name, results in retrieval_results.items():
            weight = weights.get(retrieval_name, 1.0)
            if weight <= 0:
                continue

            logger.debug(
                f"Processing {retrieval_name} results: {len(results)} memories, "
                f"weight={weight}"
            )

            # 遍历每条结果,计算 RRF 分数
            for rank, (memory, original_score) in enumerate(results, start=1):
                memory_id = memory.id

                # RRF 分数计算: weight / (k + rank)
                rrf_score = weight / (self.k + rank)

                # 累加分数 (同一记忆可能在多路召回中出现)
                if memory_id in memory_scores:
                    memory_scores[memory_id] += rrf_score
                else:
                    memory_scores[memory_id] = rrf_score
                    memory_objects[memory_id] = memory

        # 按 RRF 分数降序排序
        sorted_memories = sorted(
            memory_scores.items(), key=lambda x: x[1], reverse=True
        )

        # 构建返回结果
        reranked_results = [
            (memory_objects[memory_id], score)
            for memory_id, score in sorted_memories
        ]

        logger.info(
            f"Reranked {len(reranked_results)} unique memories from "
            f"{sum(len(r) for r in retrieval_results.values())} total results"
        )

        return reranked_results

    def rerank_weighted(
        self,
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]],
        weights: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """使用加权平均算法重排序

        加权公式: score(d) = Σ (weight_i * normalized_score_i)

        Args:
            retrieval_results: 多路召回结果
            weights: 各路召回的权重 (默认均等权重)

        Returns:
            List[Tuple[StructuredMemory, float]]: 重排序后的 (记忆, 加权分数) 列表
        """
        # 默认权重 (均等)
        if weights is None:
            weights = {key: 1.0 for key in retrieval_results.keys()}

        # 归一化权重 (使权重和为 1)
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()}

        # 记录每个记忆的加权分数
        memory_scores: Dict[int, float] = {}  # memory_id -> weighted_score
        memory_objects: Dict[int, StructuredMemory] = {}  # memory_id -> memory
        memory_count: Dict[int, int] = {}  # memory_id -> 出现次数

        # 遍历每路召回结果
        for retrieval_name, results in retrieval_results.items():
            weight = normalized_weights.get(retrieval_name, 0.0)
            if weight <= 0:
                continue

            logger.debug(
                f"Processing {retrieval_name} results: {len(results)} memories, "
                f"normalized_weight={weight:.3f}"
            )

            # 遍历每条结果,计算加权分数
            for memory, original_score in results:
                memory_id = memory.id

                # 加权分数计算: weight * score
                weighted_score = weight * original_score

                # 累加分数
                if memory_id in memory_scores:
                    memory_scores[memory_id] += weighted_score
                    memory_count[memory_id] += 1
                else:
                    memory_scores[memory_id] = weighted_score
                    memory_objects[memory_id] = memory
                    memory_count[memory_id] = 1

        # 按加权分数降序排序
        sorted_memories = sorted(
            memory_scores.items(), key=lambda x: x[1], reverse=True
        )

        # 构建返回结果
        reranked_results = [
            (memory_objects[memory_id], score)
            for memory_id, score in sorted_memories
        ]

        logger.info(
            f"Reranked {len(reranked_results)} unique memories from "
            f"{sum(len(r) for r in retrieval_results.values())} total results"
        )

        return reranked_results

    def rerank(
        self,
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]],
        weights: Optional[Dict[str, float]] = None,
        method: str = "rrf",
    ) -> List[Tuple[StructuredMemory, float]]:
        """重排序 (统一接口)

        Args:
            retrieval_results: 多路召回结果
            weights: 各路召回的权重
            method: 重排序方法 ("rrf" 或 "weighted")

        Returns:
            List[Tuple[StructuredMemory, float]]: 重排序后的结果
        """
        if method == "rrf":
            return self.rerank_rrf(retrieval_results, weights)
        elif method == "weighted":
            return self.rerank_weighted(retrieval_results, weights)
        else:
            raise ValueError(f"Unknown rerank method: {method}")


from typing import Optional  # 添加缺失的导入
