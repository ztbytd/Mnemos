"""
评测指标计算模块
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..datasets.base import ScenarioType


@dataclass
class AccuracyMetrics:
    """精度指标"""
    accuracy: float = 0.0  # 准确率
    precision: float = 0.0  # 精准率
    recall: float = 0.0  # 召回率
    f1_score: float = 0.0  # F1 分数

    def to_dict(self) -> Dict[str, float]:
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
        }


@dataclass
class PerformanceMetrics:
    """性能指标"""
    avg_latency_ms: float = 0.0  # 平均延迟
    p50_latency_ms: float = 0.0  # P50 延迟
    p95_latency_ms: float = 0.0  # P95 延迟
    p99_latency_ms: float = 0.0  # P99 延迟
    throughput_qps: float = 0.0  # 吞吐量

    def to_dict(self) -> Dict[str, float]:
        return {
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "throughput_qps": round(self.throughput_qps, 2),
        }


@dataclass
class CostMetrics:
    """成本指标"""
    total_llm_calls: int = 0  # LLM 调用次数
    total_input_tokens: int = 0  # 输入 token 数
    total_output_tokens: int = 0  # 输出 token 数
    estimated_cost_usd: Optional[float] = None  # 仅在配置真实价格时计算
    usage_by_kind: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "total_llm_calls": self.total_llm_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": (
                round(self.estimated_cost_usd, 6)
                if self.estimated_cost_usd is not None
                else None
            ),
            "pricing_configured": self.estimated_cost_usd is not None,
            "usage_by_kind": self.usage_by_kind,
        }


@dataclass
class ScenarioMetrics:
    """场景指标"""
    scenario: ScenarioType
    total_queries: int = 0
    accuracy: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    performance: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    answer_keyword_accuracy: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "scenario": self.scenario.value,
            "total_queries": self.total_queries,
            "accuracy": self.accuracy.to_dict(),
            "performance": self.performance.to_dict(),
            "answer": {
                "keyword_accuracy": (
                    round(self.answer_keyword_accuracy, 4)
                    if self.answer_keyword_accuracy is not None
                    else None
                )
            },
        }


@dataclass
class EvaluationMetrics:
    """完整评测指标"""
    dataset_name: str
    dataset_version: str
    total_queries: int = 0
    mode: str = "full"
    retrieval_applicable: bool = True

    # 全局指标
    accuracy: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    performance: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    cost: CostMetrics = field(default_factory=CostMetrics)

    # 分场景指标
    by_scenario: Dict[ScenarioType, ScenarioMetrics] = field(default_factory=dict)

    # 额外统计
    failed_queries: int = 0
    empty_results: int = 0
    unscored_abstentions: int = 0
    traceability_rate: float = 0.0
    invalid_memory_recall_rate: float = 0.0
    answer_keyword_accuracy: Optional[float] = None
    query_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "dataset": {
                "name": self.dataset_name,
                "version": self.dataset_version,
            },
            "mode": self.mode,
            "retrieval_applicable": self.retrieval_applicable,
            "summary": {
                "total_queries": self.total_queries,
                "failed_queries": self.failed_queries,
                "empty_results": self.empty_results,
                "unscored_abstentions": self.unscored_abstentions,
                "success_rate": round(
                    (self.total_queries - self.failed_queries) / self.total_queries, 4
                )
                if self.total_queries > 0 else 0.0,
            },
            "accuracy": self.accuracy.to_dict(),
            "answer": {
                "keyword_accuracy": (
                    round(self.answer_keyword_accuracy, 4)
                    if self.answer_keyword_accuracy is not None
                    else None
                ),
                "method": "required_keyword_coverage_auxiliary_not_semantic_correctness",
            },
            "performance": self.performance.to_dict(),
            "cost": self.cost.to_dict(),
            "governance": {
                "traceability_rate": round(self.traceability_rate, 4),
                "traceability_method": "source_id_presence_only",
                "invalid_memory_recall_rate": round(self.invalid_memory_recall_rate, 4),
            },
            "by_scenario": {
                scenario.value: metrics.to_dict()
                for scenario, metrics in self.by_scenario.items()
            },
            "query_results": self.query_results,
        }


class MetricsCalculator:
    """指标计算器"""

    @staticmethod
    def calculate_accuracy(
        true_positives: int,
        false_positives: int,
        false_negatives: int,
        true_negatives: int = 0,
    ) -> AccuracyMetrics:
        """
        计算精度指标

        Args:
            true_positives: 正确召回的数量
            false_positives: 错误召回的数量
            false_negatives: 漏召的数量
            true_negatives: 正确拒绝的数量（通常不适用）
        """
        total = true_positives + false_positives + false_negatives + true_negatives

        # 计算准确率
        accuracy = (true_positives + true_negatives) / total if total > 0 else 0.0

        # 计算精准率
        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )

        # 计算召回率
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )

        # 计算 F1 分数
        f1_score = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return AccuracyMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
        )

    @staticmethod
    def calculate_percentile(values: List[float], percentile: float) -> float:
        """计算百分位数"""
        if not values:
            return 0.0
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile / 100)
        return sorted_values[min(index, len(sorted_values) - 1)]

    @staticmethod
    def calculate_performance(latencies_ms: List[float]) -> PerformanceMetrics:
        """
        计算性能指标

        Args:
            latencies_ms: 延迟列表（毫秒）
        """
        if not latencies_ms:
            return PerformanceMetrics()

        avg_latency = sum(latencies_ms) / len(latencies_ms)
        p50 = MetricsCalculator.calculate_percentile(latencies_ms, 50)
        p95 = MetricsCalculator.calculate_percentile(latencies_ms, 95)
        p99 = MetricsCalculator.calculate_percentile(latencies_ms, 99)

        # 假设总测试时间（秒）
        total_time_seconds = sum(latencies_ms) / 1000
        throughput = len(latencies_ms) / total_time_seconds if total_time_seconds > 0 else 0.0

        return PerformanceMetrics(
            avg_latency_ms=avg_latency,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            p99_latency_ms=p99,
            throughput_qps=throughput,
        )

    @staticmethod
    def estimate_cost(
        input_tokens: int,
        output_tokens: int,
        embedding_tokens: int,
        input_cost_per_million: float,
        output_cost_per_million: float,
        embedding_cost_per_million: float,
    ) -> Optional[float]:
        """
        估算 LLM 成本

        Args:
            input_tokens: 输入 token 数
            output_tokens: 输出 token 数
            *_cost_per_million: 当前供应商的真实价格；负数表示未配置

        Returns:
            成本（美元）
        """
        prices = (
            input_cost_per_million,
            output_cost_per_million,
            embedding_cost_per_million,
        )
        if any(price < 0 for price in prices):
            return None
        return (
            input_tokens / 1_000_000 * input_cost_per_million
            + output_tokens / 1_000_000 * output_cost_per_million
            + embedding_tokens / 1_000_000 * embedding_cost_per_million
        )
