"""召回策略路由器单元测试

测试意图路由功能:
- 预设策略配置
- 动态权重调整
- 策略选择逻辑
"""

import pytest

from mnemos.core.retrieval.intent import QueryIntent
from mnemos.core.retrieval.router import (
    CHAT_STRATEGY,
    DEFAULT_STRATEGY,
    REVIEW_STRATEGY,
    TASK_STRATEGY,
    IntentRouter,
    RetrievalStrategy,
)


@pytest.fixture
def router():
    """创建意图路由器实例"""
    return IntentRouter()


class TestRetrievalStrategy:
    """测试召回策略配置"""

    def test_strategy_creation(self):
        """测试策略创建"""
        strategy = RetrievalStrategy(
            semantic_weight=0.5,
            keyword_weight=0.3,
            temporal_weight=0.2,
            min_confidence=0.7,
            time_decay_factor=0.1,
            enable_l0_drill=False,
            show_evidence_chain=True,
        )
        assert strategy.semantic_weight == 0.5
        assert strategy.keyword_weight == 0.3
        assert strategy.temporal_weight == 0.2
        assert strategy.min_confidence == 0.7
        assert strategy.time_decay_factor == 0.1
        assert strategy.enable_l0_drill is False
        assert strategy.show_evidence_chain is True

    def test_strategy_validation_weight_range(self):
        """测试权重范围验证"""
        # 正常范围
        RetrievalStrategy(
            semantic_weight=0.5,
            keyword_weight=0.5,
            temporal_weight=0.5,
            min_confidence=0.5,
            time_decay_factor=0.1,
            enable_l0_drill=False,
            show_evidence_chain=False,
        )

        # 超出范围应抛出异常
        with pytest.raises(ValueError, match="semantic_weight"):
            RetrievalStrategy(
                semantic_weight=1.5,  # 超出范围
                keyword_weight=0.5,
                temporal_weight=0.5,
                min_confidence=0.5,
                time_decay_factor=0.1,
                enable_l0_drill=False,
                show_evidence_chain=False,
            )

    def test_strategy_validation_confidence(self):
        """测试置信度范围验证"""
        with pytest.raises(ValueError, match="min_confidence"):
            RetrievalStrategy(
                semantic_weight=0.5,
                keyword_weight=0.5,
                temporal_weight=0.5,
                min_confidence=1.5,  # 超出范围
                time_decay_factor=0.1,
                enable_l0_drill=False,
                show_evidence_chain=False,
            )

    def test_strategy_validation_time_decay(self):
        """测试时间衰减因子验证"""
        with pytest.raises(ValueError, match="time_decay_factor"):
            RetrievalStrategy(
                semantic_weight=0.5,
                keyword_weight=0.5,
                temporal_weight=0.5,
                min_confidence=0.5,
                time_decay_factor=-0.1,  # 负数
                enable_l0_drill=False,
                show_evidence_chain=False,
            )

    def test_to_weights_dict(self):
        """测试转换为权重字典"""
        strategy = RetrievalStrategy(
            semantic_weight=0.5,
            keyword_weight=0.3,
            temporal_weight=0.2,
            min_confidence=0.7,
            time_decay_factor=0.1,
            enable_l0_drill=False,
            show_evidence_chain=True,
        )
        weights = strategy.to_weights_dict()
        assert weights == {
            "semantic": 0.5,
            "keyword": 0.3,
            "temporal": 0.2,
        }

    def test_get_description(self):
        """测试策略描述生成"""
        strategy = RetrievalStrategy(
            semantic_weight=0.5,
            keyword_weight=0.3,
            temporal_weight=0.2,
            min_confidence=0.7,
            time_decay_factor=0.1,
            enable_l0_drill=True,
            show_evidence_chain=True,
        )
        desc = strategy.get_description()
        assert "semantic" in desc
        assert "keyword" in desc
        assert "temporal" in desc
        assert "l0_drill" in desc


class TestPresetStrategies:
    """测试预设策略配置"""

    def test_chat_strategy(self):
        """测试闲聊策略配置"""
        assert CHAT_STRATEGY.semantic_weight == 0.6
        assert CHAT_STRATEGY.temporal_weight == 0.2  # 优先最近记忆
        assert CHAT_STRATEGY.min_confidence == 0.3  # 低置信度阈值
        assert CHAT_STRATEGY.time_decay_factor == 0.1  # 较大的时间衰减
        assert CHAT_STRATEGY.enable_l0_drill is False
        assert CHAT_STRATEGY.show_evidence_chain is False

    def test_task_strategy(self):
        """测试任务执行策略配置"""
        assert TASK_STRATEGY.semantic_weight == 0.5
        assert TASK_STRATEGY.keyword_weight == 0.4
        assert TASK_STRATEGY.min_confidence == 0.7  # 高置信度阈值
        assert TASK_STRATEGY.time_decay_factor == 0.05  # 较小的时间衰减
        assert TASK_STRATEGY.enable_l0_drill is False
        assert TASK_STRATEGY.show_evidence_chain is True

    def test_review_strategy(self):
        """测试复核策略配置"""
        assert REVIEW_STRATEGY.keyword_weight == 0.5  # 关键词更重要
        assert REVIEW_STRATEGY.min_confidence == 0.0  # 不过滤
        assert REVIEW_STRATEGY.time_decay_factor == 0.0  # 不应用时间衰减
        assert REVIEW_STRATEGY.enable_l0_drill is True  # 启用下钻
        assert REVIEW_STRATEGY.show_evidence_chain is True

    def test_default_strategy(self):
        """测试默认策略配置"""
        assert DEFAULT_STRATEGY.semantic_weight == 0.5
        assert DEFAULT_STRATEGY.keyword_weight == 0.4
        assert DEFAULT_STRATEGY.temporal_weight == 0.1
        assert DEFAULT_STRATEGY.min_confidence == 0.5
        assert DEFAULT_STRATEGY.show_evidence_chain is True


class TestIntentRouter:
    """测试意图路由器"""

    def test_router_initialization(self, router):
        """测试路由器初始化"""
        strategies = router.get_all_strategies()
        assert len(strategies) == 5
        assert QueryIntent.CHAT in strategies
        assert QueryIntent.TASK in strategies
        assert QueryIntent.REVIEW in strategies
        assert QueryIntent.HISTORY in strategies
        assert QueryIntent.UNKNOWN in strategies

    def test_route_chat_intent(self, router):
        """测试路由闲聊意图"""
        strategy = router.route(QueryIntent.CHAT)
        assert strategy.semantic_weight == CHAT_STRATEGY.semantic_weight
        assert strategy.min_confidence == CHAT_STRATEGY.min_confidence
        assert strategy.enable_l0_drill is False

    def test_route_task_intent(self, router):
        """测试路由任务意图"""
        strategy = router.route(QueryIntent.TASK)
        assert strategy.semantic_weight == TASK_STRATEGY.semantic_weight
        assert strategy.min_confidence == TASK_STRATEGY.min_confidence
        assert strategy.show_evidence_chain is True

    def test_route_review_intent(self, router):
        """测试路由复核意图"""
        strategy = router.route(QueryIntent.REVIEW)
        assert strategy.keyword_weight == REVIEW_STRATEGY.keyword_weight
        assert strategy.min_confidence == REVIEW_STRATEGY.min_confidence
        assert strategy.enable_l0_drill is True

    def test_route_unknown_intent(self, router):
        """测试路由未知意图"""
        strategy = router.route(QueryIntent.UNKNOWN)
        assert strategy.semantic_weight == DEFAULT_STRATEGY.semantic_weight
        assert strategy.min_confidence == DEFAULT_STRATEGY.min_confidence

    def test_history_route_includes_inactive_versions(self, router):
        strategy = router.route(QueryIntent.HISTORY)
        assert strategy.include_inactive is True

    def test_route_with_override(self, router):
        """测试带覆盖参数的路由"""
        strategy = router.route(
            QueryIntent.CHAT,
            override_params={
                "min_confidence": 0.9,
                "semantic_weight": 0.8,
            },
        )
        # 覆盖参数应该生效
        assert strategy.min_confidence == 0.9
        assert strategy.semantic_weight == 0.8
        # 其他参数保持不变
        assert strategy.keyword_weight == CHAT_STRATEGY.keyword_weight

    def test_update_strategy(self, router):
        """测试更新策略"""
        new_strategy = RetrievalStrategy(
            semantic_weight=0.9,
            keyword_weight=0.1,
            temporal_weight=0.0,
            min_confidence=0.8,
            time_decay_factor=0.2,
            enable_l0_drill=True,
            show_evidence_chain=False,
        )
        router.update_strategy(QueryIntent.CHAT, new_strategy)

        # 验证更新
        updated_strategy = router.route(QueryIntent.CHAT)
        assert updated_strategy.semantic_weight == 0.9
        assert updated_strategy.min_confidence == 0.8

    def test_custom_strategies(self):
        """测试自定义策略映射"""
        custom_chat = RetrievalStrategy(
            semantic_weight=1.0,
            keyword_weight=0.0,
            temporal_weight=0.0,
            min_confidence=0.9,
            time_decay_factor=0.0,
            enable_l0_drill=False,
            show_evidence_chain=False,
        )

        custom_router = IntentRouter(
            custom_strategies={QueryIntent.CHAT: custom_chat}
        )

        strategy = custom_router.route(QueryIntent.CHAT)
        assert strategy.semantic_weight == 1.0
        assert strategy.min_confidence == 0.9


class TestStrategyDifferences:
    """测试不同意图下策略的差异性"""

    def test_chat_vs_task_confidence(self, router):
        """测试闲聊和任务的置信度阈值差异"""
        chat_strategy = router.route(QueryIntent.CHAT)
        task_strategy = router.route(QueryIntent.TASK)

        # 任务执行应该有更高的置信度要求
        assert task_strategy.min_confidence > chat_strategy.min_confidence

    def test_chat_vs_task_temporal_weight(self, router):
        """测试闲聊和任务的时序权重差异"""
        chat_strategy = router.route(QueryIntent.CHAT)
        task_strategy = router.route(QueryIntent.TASK)

        # 闲聊应该更重视最近记忆
        assert chat_strategy.temporal_weight > task_strategy.temporal_weight

    def test_review_l0_drill_enabled(self, router):
        """测试复核场景启用 L0 下钻"""
        chat_strategy = router.route(QueryIntent.CHAT)
        task_strategy = router.route(QueryIntent.TASK)
        review_strategy = router.route(QueryIntent.REVIEW)

        # 只有复核场景启用 L0 下钻
        assert chat_strategy.enable_l0_drill is False
        assert task_strategy.enable_l0_drill is False
        assert review_strategy.enable_l0_drill is True

    def test_review_no_filtering(self, router):
        """测试复核场景不过滤记忆"""
        review_strategy = router.route(QueryIntent.REVIEW)

        # 复核场景应该显示所有记忆
        assert review_strategy.min_confidence == 0.0
        assert review_strategy.time_decay_factor == 0.0


@pytest.mark.parametrize(
    "intent,expected_weights_sum",
    [
        (QueryIntent.CHAT, 1.0),
        (QueryIntent.TASK, 1.0),
        (QueryIntent.REVIEW, 1.0),
        (QueryIntent.HISTORY, 1.0),
        (QueryIntent.UNKNOWN, 1.0),
    ],
)
def test_strategy_weights_sum(intent, expected_weights_sum):
    """参数化测试:验证各策略的权重总和"""
    router = IntentRouter()
    strategy = router.route(intent)
    weights = strategy.to_weights_dict()
    total = sum(weights.values())
    assert abs(total - expected_weights_sum) < 0.01  # 允许浮点误差
