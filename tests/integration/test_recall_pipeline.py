"""召回 Pipeline 集成测试"""

import pytest
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from mnemos.core.retrieval.service import RecallService
from mnemos.core.retrieval.intent import QueryIntent, QueryInterpretation, TemporalFocus
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from tests.semantic_fixtures import response
from mnemos.core.retrieval.retrievers.temporal import TimeRange
from mnemos.storage.models import StructuredMemory, VectorMemory, RawEvent
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.storage.repositories.raw_events import RawEventRepository


def controlled_selector(service, answer_ids, bridge_ids=()):
    """Mock only the semantic model; run the real ID/source/role validators."""
    def create(**request):
        payload = json.loads(request["messages"][1]["content"])
        by_id = {candidate["id"]: candidate for candidate in payload["candidates"]}
        required = set(answer_ids) | set(bridge_ids)
        assert required <= by_id.keys(), "Retrieval lost a required fixture premise"
        decisions = []
        for mid in answer_ids:
            premises = [mid, *bridge_ids]
            refs = [ref for value in premises for event in by_id[value]["source_events"]
                    for ref in event["source_refs"]]
            decisions.append({"memory_id": mid, "role": "answer",
                           "needs": ["Fixture's requested relation"],
                           "identity": "context" if bridge_ids else "direct",
                           "bridge_ids": list(bridge_ids), "source_refs": refs})
        decisions.extend({"memory_id": mid, "role": "bridge"} for mid in bridge_ids if mid not in answer_ids)
        return response({"decisions": decisions})
    service.evidence_selector = EvidenceSelector(
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=create)))),
        async_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=create)))),
    )


def controlled_fact_lookup(service, answer_ids):
    service.intent_classifier = SimpleNamespace(classify_detailed=lambda _query: QueryInterpretation(
        QueryIntent.TASK, .9, TemporalFocus.UNKNOWN, ("喜欢", "生日", "住在"), "已记录的用户事实"))
    controlled_selector(service, answer_ids)


@pytest.fixture(autouse=True)
def configure_mock_embedding_client(monkeypatch):
    """Allow construction while every embedding call remains test-controlled."""
    import mnemos.utils.embedding as embedding_module

    monkeypatch.setattr(embedding_module.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(embedding_module, "_embedding_service", None)


@pytest.fixture
def setup_test_data(db_session):
    """准备测试数据"""
    tenant_id = "test-tenant"
    user_id = "test-user"

    # 创建原始事件
    raw_repo = RawEventRepository(db_session)
    event1 = raw_repo.create(
        event_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        event_type="message",
        content={"role": "user", "text": "我喜欢吃苹果"},
    )
    event2 = raw_repo.create(
        event_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        event_type="message",
        content={"role": "user", "text": "我的生日是1990年1月1日"},
    )
    event3 = raw_repo.create(
        event_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        event_type="message",
        content={"role": "user", "text": "我住在北京"},
    )

    # 创建结构化记忆
    memory_repo = StructuredMemoryRepository(db_session)
    memory1 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="preference",
        content="用户喜欢吃苹果",
        source_event_ids=[event1.event_id],
        confidence=0.9,
    )
    memory2 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="profile",
        content="用户的生日是1990年1月1日",
        source_event_ids=[event2.event_id],
        confidence=0.95,
    )
    memory3 = memory_repo.create(
        memory_id=uuid4(),
        tenant_id=tenant_id,
        user_id=user_id,
        memory_type="fact",
        content="用户住在北京",
        source_event_ids=[event3.event_id],
        confidence=0.85,
    )

    # 创建向量记忆 (模拟向量)
    vector_repo = VectorMemoryRepository(db_session)
    vector_repo.create(
        memory_id=memory1.id,
        tenant_id=tenant_id,
        user_id=user_id,
        embedding=[0.1] * 3072,  # 模拟向量
    )
    vector_repo.create(
        memory_id=memory2.id,
        tenant_id=tenant_id,
        user_id=user_id,
        embedding=[0.2] * 3072,
    )
    vector_repo.create(
        memory_id=memory3.id,
        tenant_id=tenant_id,
        user_id=user_id,
        embedding=[0.3] * 3072,
    )

    db_session.commit()

    return {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "memories": [memory1, memory2, memory3],
        "events": [event1, event2, event3],
    }


class TestRecallService:
    """RecallService 集成测试"""

    def test_sync_recall_accepts_empty_evidence_selection(
        self, db_session, setup_test_data
    ):
        service = RecallService(
            db_session, enable_semantic=False, enable_temporal=False
        )
        service.intent_classifier = SimpleNamespace(
            classify_detailed=lambda _query: QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN,
                ("住在",), "居住城市",
            )
        )
        service.evidence_selector = SimpleNamespace(
            max_candidates=10,
            select=lambda *_args, **_kwargs: ([], "selected"),
        )

        results, _intent, _confidence = service.recall(
            query="住在哪座城市？", tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"], limit=10,
        )

        assert results == []

    def test_direct_lookup_does_not_expand_subject_without_entity_clue(
        self, db_session, setup_test_data
    ):
        repo = StructuredMemoryRepository(db_session)
        original = RawEventRepository(db_session).create(
            event_id=uuid4(), tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"], event_type="message",
            content={"role": "user", "text": "我的宠物叫豆豆，爱吃鱼。"},
        )
        common = dict(
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            memory_type="fact",
            source_event_ids=[original.event_id],
            confidence=0.95,
        )
        pet_name = repo.create(
            memory_id=uuid4(), content="宠物名为豆豆",
            structured_data={"subject": "pet-1", "attribute": "name", "value": "豆豆"},
            **common,
        )
        repo.create(
            memory_id=uuid4(), content="爱吃鱼",
            structured_data={"subject": "pet-1", "attribute": "food", "value": "鱼"},
            **common,
        )
        db_session.commit()

        service = RecallService(
            db_session, enable_semantic=False, enable_temporal=False
        )
        service.intent_classifier = SimpleNamespace(
            classify_detailed=lambda _query: QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN,
                ("宠物名",), "宠物的名字",
            )
        )
        controlled_selector(service, [pet_name.id])
        results, _intent, _confidence = service.recall(
            query="宠物叫什么？", tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"], limit=10,
        )

        assert [item.memory.content for item in results] == ["宠物名为豆豆"]

    @pytest.mark.asyncio
    async def test_async_multi_hop_expansion_records_retrieval_trace(
        self, async_db_session, monkeypatch
    ):
        source = await RawEventRepository(async_db_session).create_async(
            event_id=uuid4(), tenant_id="async-bridge-tenant",
            user_id="async-bridge-user", event_type="message",
            content={"role": "user", "text": "银杏模块计划交付到长沙"},
        )
        owner_source = await RawEventRepository(async_db_session).create_async(
            event_id=uuid4(), tenant_id="async-bridge-tenant", user_id="async-bridge-user",
            event_type="message", content={"role": "user", "text": "银杏模块负责人是林翎"},
        )
        repository = StructuredMemoryRepository(async_db_session)
        common = dict(
            tenant_id="async-bridge-tenant", user_id="async-bridge-user",
            memory_type="fact", source_event_ids=[source.event_id],
            confidence=0.95,
        )
        destination = await repository.create_async(
            memory_id=uuid4(), content="银杏模块计划交付到长沙",
            structured_data={"subject": "银杏模块", "attribute": "delivery_city", "value": "长沙"},
            assertion_status="planned",
            valid_from=datetime.now(timezone.utc) - timedelta(days=2),
            valid_to=datetime.now(timezone.utc) - timedelta(days=1),
            **common,
        )
        owner = await repository.create_async(
            memory_id=uuid4(), content="银杏模块负责人是林翎",
            structured_data={"subject": "银杏模块", "attribute": "owner", "value": "林翎"},
            **{**common, "source_event_ids": [owner_source.event_id]},
        )
        vector_repo = VectorMemoryRepository(async_db_session)
        for item in (destination, owner):
            await vector_repo.create_async(memory_id=item.id, tenant_id=item.tenant_id,
                                            user_id=item.user_id, embedding=[.1]*3072)
        await repository.create_async(
            memory_id=uuid4(), content="浅湾指南交付到烟台",
            structured_data={"subject": "浅湾指南", "attribute": "delivery_city", "value": "烟台"},
            **common,
        )
        await async_db_session.commit()

        class Classifier:
            async def classify_detailed_async(self, _query):
                return QueryInterpretation(
                    QueryIntent.TASK, 0.9, TemporalFocus.CURRENT,
                    ("长沙",), "负责人", True, entity_clues=("长沙",),
                )

        service = RecallService(
            async_db_session, enable_semantic=True, enable_temporal=False
        )
        from mnemos.utils.embedding import EmbeddingService
        monkeypatch.setattr(EmbeddingService, "generate_embedding_async", AsyncMock(return_value=[.1]*3072))
        service.intent_classifier = Classifier()
        controlled_selector(service, [owner.id], [destination.id])
        trace = {}
        results, _intent, _confidence = await service.recall_async(
            query="交付到长沙的项目，负责人是谁？",
            tenant_id="async-bridge-tenant", user_id="async-bridge-user",
            limit=2, diagnostics=trace,
        )

        assert [item.memory.id for item in results] == [owner.id, destination.id]
        assert set(trace["ranked_candidate_ids"]) == {destination.id, owner.id}
        assert trace["expanded_candidate_ids"] == trace["ranked_candidate_ids"]
        assert trace["selected_candidate_ids"] == [owner.id, destination.id]
        assert trace["selection_requirements"][0]["bridge_ids"] == [destination.id]
        assert results[0].source_ref.event_ids == [str(owner_source.event_id)]
        assert results[1].source_ref.event_ids == [str(source.event_id)]

    def test_current_question_keeps_planned_destination_as_multi_hop_bridge(
        self, db_session, setup_test_data, monkeypatch
    ):
        repo = StructuredMemoryRepository(db_session)
        source = RawEventRepository(db_session).create(
            event_id=uuid4(), tenant_id=setup_test_data["tenant_id"], user_id=setup_test_data["user_id"],
            event_type="message", content={"role":"user", "text":"银杏模块计划交付到长沙，负责人是林翎。"},
        )
        source_id = source.event_id
        shared = dict(
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            memory_type="fact",
            source_event_ids=[source_id],
            confidence=0.95,
        )
        destination = repo.create(
            memory_id=uuid4(), content="银杏模块计划交付到长沙",
            structured_data={"subject": "银杏模块", "attribute": "delivery_city", "value": "长沙"},
            fact_time_scope="future", assertion_status="planned", **shared,
        )
        owner = repo.create(
            memory_id=uuid4(), content="银杏模块负责人是林翎",
            structured_data={"subject": "银杏模块", "attribute": "owner", "value": "林翎"},
            **shared,
        )
        vector_repo = VectorMemoryRepository(db_session)
        for item in (destination, owner):
            vector_repo.create(memory_id=item.id, tenant_id=item.tenant_id, user_id=item.user_id,
                               embedding=[.1]*3072)
        repo.create(
            memory_id=uuid4(), tenant_id="different-tenant",
            user_id=setup_test_data["user_id"], memory_type="fact",
            content="银杏模块负责人是错误租户的人",
            structured_data={"subject": "银杏模块", "attribute": "owner", "value": "错误"},
            source_event_ids=[source_id], confidence=0.95,
        )
        repo.create(
            memory_id=uuid4(), agent_id="different-agent",
            content="银杏模块负责人是另一个 Agent 的人",
            structured_data={"subject": "银杏模块", "attribute": "owner", "value": "错误"},
            **shared,
        )
        db_session.commit()

        service = RecallService(
            db_session, enable_semantic=True, enable_temporal=False
        )
        from mnemos.utils.embedding import EmbeddingService
        monkeypatch.setattr(EmbeddingService, "generate_embedding", Mock(return_value=[.1]*3072))
        service.intent_classifier = SimpleNamespace(
            classify_detailed=lambda _query: QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.CURRENT, ("长沙",), "负责人",
                entity_clues=("长沙",),
            )
        )
        controlled_selector(service, [owner.id], [destination.id])
        results, _intent, _confidence = service.recall(
            query="交付到长沙的项目，负责人是谁？",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"], limit=2,
        )

        assert [item.memory.id for item in results] == [owner.id, destination.id]
        assert results[0].evidence_role == "answer"
        assert results[1].evidence_role == "bridge"

    def test_keyword_only_recall_uses_model_clues_for_chinese(
        self, db_session, setup_test_data
    ):
        service = RecallService(
            db_session,
            enable_intent_routing=True,
            enable_semantic=False,
            enable_temporal=False,
        )
        service.intent_classifier = SimpleNamespace(
            classify_detailed=lambda _query: QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN, ("住在",), "居住城市"
            )
        )

        controlled_selector(service, [setup_test_data["memories"][2].id])

        results, _intent, _confidence = service.recall(
            query="我住在哪座城市？",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            min_confidence=0.3,
        )

        assert [result.memory.content for result in results] == ["用户住在北京"]

    def test_unbounded_temporal_recall_does_not_add_unrelated_memories(
        self, db_session, setup_test_data
    ):
        service = RecallService(
            db_session,
            enable_intent_routing=True,
            enable_semantic=False,
            enable_keyword=True,
            enable_temporal=True,
        )
        service.intent_classifier = SimpleNamespace(
            classify_detailed=lambda _query: QueryInterpretation(
                QueryIntent.TASK, 0.9, TemporalFocus.UNKNOWN, ("住在",), "居住城市"
            )
        )

        controlled_selector(service, [setup_test_data["memories"][2].id])

        results, _intent, _confidence = service.recall(
            query="我住在哪座城市？",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            min_confidence=0.3,
        )

        assert [result.memory.content for result in results] == ["用户住在北京"]

    def test_recall_basic(self, db_session, setup_test_data, monkeypatch):
        """测试基本召回功能"""
        # Mock embedding service
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072  # 返回模拟向量

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        # 初始化召回服务
        service = RecallService(db_session)

        # 执行召回
        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="苹果",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
        )

        # 验证结果
        assert len(results) > 0
        assert all(hasattr(r, "memory") for r in results)
        assert all(hasattr(r, "score") for r in results)
        assert all(hasattr(r, "source_ref") for r in results)
        assert all(hasattr(r, "confidence") for r in results)

    def test_recall_with_min_confidence(
        self, db_session, setup_test_data, monkeypatch
    ):
        """测试置信度过滤"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        # 设置较高的置信度阈值
        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="苹果",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            min_confidence=0.9,
        )

        # 验证所有结果的置信度都 >= 0.9
        for result in results:
            assert result.confidence >= 0.9

    def test_recall_with_token_budget(
        self, db_session, setup_test_data, monkeypatch
    ):
        """测试 token budget 控制"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        # 设置很小的 token budget
        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="用户信息",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            token_budget=20,  # 只能容纳很少的内容
        )

        # 验证返回的记忆数量受限
        assert len(results) < len(setup_test_data["memories"])

    def test_recall_with_time_range(
        self, db_session, setup_test_data, monkeypatch
    ):
        """测试时间范围过滤"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        # 设置时间范围 (只召回最近 1 小时的记忆)
        now = datetime.now(timezone.utc)
        time_range = TimeRange(start=now - timedelta(hours=1), end=now)

        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="用户",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            time_range=time_range,
        )

        # 验证所有结果都在时间范围内
        for result in results:
            assert result.memory.created_at >= time_range.start
            assert result.memory.created_at <= time_range.end

    def test_recall_empty_results(self, db_session, monkeypatch):
        """测试空结果"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        # 查询不存在的用户
        controlled_fact_lookup(service, [])

        results, _intent, _confidence = service.recall(
            query="测试",
            tenant_id="non-existent",
            user_id="non-existent",
            limit=10,
        )

        # 验证返回空列表
        assert results == []

    def test_recall_with_custom_weights(
        self, db_session, setup_test_data, monkeypatch
    ):
        """测试自定义召回权重"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        # 只使用语义召回,权重最高
        weights = {
            "semantic": 1.0,
            "keyword": 0.0,
            "temporal": 0.0,
        }

        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="苹果",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
            weights=weights,
        )

        # 验证有结果返回
        assert len(results) > 0

    def test_evidence_chain_completeness(
        self, db_session, setup_test_data, monkeypatch
    ):
        """测试证据链完整性"""
        from mnemos.utils.embedding import EmbeddingService

        def mock_generate_embedding(self, text):
            return [0.15] * 3072

        monkeypatch.setattr(
            EmbeddingService, "generate_embedding", mock_generate_embedding
        )

        service = RecallService(db_session)

        controlled_fact_lookup(service, [item.id for item in setup_test_data["memories"]])

        results, _intent, _confidence = service.recall(
            query="用户",
            tenant_id=setup_test_data["tenant_id"],
            user_id=setup_test_data["user_id"],
            limit=10,
        )

        # 验证每条结果都有完整的证据链
        for result in results:
            assert result.source_ref is not None
            assert len(result.source_ref.event_ids) > 0
            assert result.source_ref.created_at is not None
            assert result.valid_period is not None
            assert result.valid_period.valid_from is not None
