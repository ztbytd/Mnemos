"""召回策略路由器 - 根据意图动态调整召回策略

根据不同的任务意图,返回召回策略配置:
- CHAT/UNKNOWN: 不检索个人记忆
- TASK: 高精度召回,语义+关键词并重
- REVIEW: 启用 L0 下钻,展示完整证据链
"""

import logging
from dataclasses import dataclass, replace
from typing import Optional

from mnemos.core.retrieval.intent import MemoryNeed, QueryIntent

logger = logging.getLogger(__name__)


@dataclass
class RetrievalStrategy:
    """召回策略配置

    定义多路召回的权重和过滤参数
    """

    # 多路召回权重
    semantic_weight: float  # 语义召回权重
    keyword_weight: float  # 关键词召回权重
    temporal_weight: float  # 时序召回权重

    # 过滤参数
    min_confidence: float  # 最低置信度阈值
    time_decay_factor: float  # 时间衰减因子

    # 特殊能力
    enable_l0_drill: bool  # 是否启用 L0 原文下钻
    show_evidence_chain: bool  # 是否在响应中展示证据链
    include_inactive: bool = False  # 是否召回已失效的历史版本
    retrieve_memory: bool = True  # 此类请求是否需要个人记忆

    def __post_init__(self):
        """验证权重和参数范围"""
        # 验证权重范围
        if not (0 <= self.semantic_weight <= 1):
            raise ValueError("semantic_weight must be in [0, 1]")
        if not (0 <= self.keyword_weight <= 1):
            raise ValueError("keyword_weight must be in [0, 1]")
        if not (0 <= self.temporal_weight <= 1):
            raise ValueError("temporal_weight must be in [0, 1]")

        # 验证置信度范围
        if not (0 <= self.min_confidence <= 1):
            raise ValueError("min_confidence must be in [0, 1]")

        # 验证时间衰减因子
        if self.time_decay_factor < 0:
            raise ValueError("time_decay_factor must be >= 0")

    def to_weights_dict(self) -> dict:
        """转换为权重字典 (用于 RecallService)"""
        return {
            "semantic": self.semantic_weight,
            "keyword": self.keyword_weight,
            "temporal": self.temporal_weight,
        }

    def get_description(self) -> str:
        """获取策略描述"""
        if not self.retrieve_memory:
            return "none"
        parts = []
        if self.semantic_weight > 0:
            parts.append(f"semantic({self.semantic_weight:.1f})")
        if self.keyword_weight > 0:
            parts.append(f"keyword({self.keyword_weight:.1f})")
        if self.temporal_weight > 0:
            parts.append(f"temporal({self.temporal_weight:.1f})")

        strategy = "+".join(parts) if parts else "none"

        if self.enable_l0_drill:
            strategy += "+l0_drill"

        return strategy


# ============================================================================
# 预设策略
# ============================================================================

# 闲聊策略: 权重保留供自定义覆盖；默认跳过记忆检索
CHAT_STRATEGY = RetrievalStrategy(
    semantic_weight=0.6,
    keyword_weight=0.2,
    temporal_weight=0.2,  # 闲聊优先最近记忆
    min_confidence=0.3,  # 低置信度阈值
    time_decay_factor=0.1,  # 较大的时间衰减
    enable_l0_drill=False,
    show_evidence_chain=False,
    retrieve_memory=False,
)

# 任务执行策略: 高精度召回,多路并重
TASK_STRATEGY = RetrievalStrategy(
    semantic_weight=0.5,
    keyword_weight=0.4,
    temporal_weight=0.1,
    min_confidence=0.7,  # 高置信度阈值
    time_decay_factor=0.05,  # 较小的时间衰减
    enable_l0_drill=False,
    show_evidence_chain=True,  # 显示证据链
)

# 复核策略: 启用 L0 下钻,显示所有证据
REVIEW_STRATEGY = RetrievalStrategy(
    semantic_weight=0.4,
    keyword_weight=0.5,  # 关键词召回更重要
    temporal_weight=0.1,
    min_confidence=0.0,  # 不过滤,显示所有
    time_decay_factor=0.0,  # 不应用时间衰减
    enable_l0_drill=True,  # 启用 L0 下钻
    show_evidence_chain=True,
)

HISTORY_STRATEGY = RetrievalStrategy(
    semantic_weight=0.5,
    keyword_weight=0.4,
    temporal_weight=0.1,
    min_confidence=0.0,
    time_decay_factor=0.0,
    enable_l0_drill=False,
    show_evidence_chain=True,
    include_inactive=True,
)

# 未知意图策略: 默认跳过记忆检索
DEFAULT_STRATEGY = RetrievalStrategy(
    semantic_weight=0.5,
    keyword_weight=0.4,
    temporal_weight=0.1,
    min_confidence=0.5,
    time_decay_factor=0.05,
    enable_l0_drill=False,
    show_evidence_chain=True,
    retrieve_memory=False,
)

# 预设策略映射
INTENT_STRATEGIES = {
    QueryIntent.CHAT: CHAT_STRATEGY,
    QueryIntent.TASK: TASK_STRATEGY,
    QueryIntent.REVIEW: REVIEW_STRATEGY,
    QueryIntent.HISTORY: HISTORY_STRATEGY,
    QueryIntent.UNKNOWN: DEFAULT_STRATEGY,
}


class IntentRouter:
    """意图路由器

    根据查询意图返回对应的召回策略配置
    """

    def __init__(
        self,
        custom_strategies: Optional[dict[QueryIntent, RetrievalStrategy]] = None,
    ):
        """初始化路由器

        Args:
            custom_strategies: 自定义策略映射 (可选,覆盖默认策略)
        """
        # 使用自定义策略或默认策略
        self.strategies = custom_strategies or INTENT_STRATEGIES.copy()
        logger.info(f"IntentRouter initialized with {len(self.strategies)} strategies")

    def route(
        self,
        intent: QueryIntent,
        override_params: Optional[dict] = None,
        *,
        memory_need: MemoryNeed | None = None,
    ) -> RetrievalStrategy:
        """根据意图返回召回策略

        Args:
            intent: 查询意图
            override_params: 覆盖参数 (可选,用于动态调整)

        Returns:
            RetrievalStrategy: 召回策略配置
        """
        # 获取预设策略
        strategy = self.strategies.get(intent, DEFAULT_STRATEGY)
        if intent in {QueryIntent.CHAT, QueryIntent.UNKNOWN} and memory_need in {MemoryNeed.PERSONAL, MemoryNeed.PROBE}:
            strategy = self.strategies.get(QueryIntent.TASK, TASK_STRATEGY)
        elif memory_need == MemoryNeed.NONE:
            strategy = replace(strategy, retrieve_memory=False)

        if memory_need == MemoryNeed.PROBE:
            # A probe has not established which time version is needed. Keep
            # scoped historical candidates for the bounded source review rather
            # than silently applying TASK's current-only/confidence prefilter.
            strategy = replace(strategy, include_inactive=True, min_confidence=0.0)

        # 如果有覆盖参数,创建新的策略实例
        if override_params:
            # 复制当前策略的参数
            params = {
                "semantic_weight": strategy.semantic_weight,
                "keyword_weight": strategy.keyword_weight,
                "temporal_weight": strategy.temporal_weight,
                "min_confidence": strategy.min_confidence,
                "time_decay_factor": strategy.time_decay_factor,
                "enable_l0_drill": strategy.enable_l0_drill,
                "show_evidence_chain": strategy.show_evidence_chain,
                "include_inactive": strategy.include_inactive,
                "retrieve_memory": strategy.retrieve_memory,
            }

            # 应用覆盖参数
            params.update(override_params)

            # 创建新策略
            strategy = RetrievalStrategy(**params)
            logger.debug(f"Applied override params: {override_params}")

        logger.info(
            f"Routed to strategy for intent {intent.value}: "
            f"{strategy.get_description()}"
        )
        return strategy

    def update_strategy(
        self,
        intent: QueryIntent,
        strategy: RetrievalStrategy,
    ) -> None:
        """更新指定意图的策略

        Args:
            intent: 查询意图
            strategy: 新的策略配置
        """
        self.strategies[intent] = strategy
        logger.info(f"Updated strategy for intent {intent.value}")

    def get_all_strategies(self) -> dict[QueryIntent, RetrievalStrategy]:
        """获取所有策略配置

        Returns:
            dict: 意图到策略的映射
        """
        return self.strategies.copy()
