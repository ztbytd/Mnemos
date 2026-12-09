"""写入 Pipeline 集成测试

测试完整的写入流程:
- L0 原样写入
- 分类器过滤
- LLM 抽取 (mock)
- 冲突检测
- 异步任务队列
"""

from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from mnemos.core.ingestion.classifier import ExtractionClassifier
from mnemos.core.ingestion.conflict import ConflictDetector
from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.core.ingestion.service import IngestionService
from mnemos.storage.models import StructuredMemory
from mnemos.storage.repositories.extraction_queue import ExtractionQueueRepository
from mnemos.storage.repositories.raw_events import RawEventRepository
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from tests.semantic_fixtures import decision, response, reviewed_payload


class TestIngestionService:
    """测试写入服务"""

    def test_write_raw_event_with_extraction(self, db_session: Session) -> None:
        """测试写入事件并触发抽取"""
        service = IngestionService(db_session)

        # 写入一条值得抽取的消息
        event, extraction_queued = service.write_raw_event(
            tenant_id="test-tenant",
            user_id="user-123",
            event_type="message",
            content={
                "role": "user",
                "text": "我喜欢喝拿铁,不加糖",
            },
        )

        assert event is not None
        assert event.event_id is not None
        assert event.tenant_id == "test-tenant"
        assert event.user_id == "user-123"
        assert extraction_queued is True

        # 验证 L0 写入
        raw_event_repo = RawEventRepository(db_session)
        saved_event = raw_event_repo.get_by_event_id(event.event_id)
        assert saved_event is not None
        assert saved_event.content["text"] == "我喜欢喝拿铁,不加糖"

        # 验证任务入队
        queue_repo = ExtractionQueueRepository(db_session)
        task = queue_repo.get_by_event_id(event.event_id)
        assert task is not None
        assert task.status == "pending"
        assert task.user_id == "user-123"

    def test_write_raw_event_without_extraction(self, db_session: Session) -> None:
        """助手消息写入 L0，但不得进入用户记忆抽取。"""
        service = IngestionService(db_session)

        # 写入一条不值得抽取的消息
        event, extraction_queued = service.write_raw_event(
            tenant_id="test-tenant",
            user_id="user-123",
            event_type="message",
            content={
                "role": "assistant",
                "text": "这是助手回复",
            },
        )

        assert event is not None
        assert extraction_queued is False

        # 验证任务未入队
        queue_repo = ExtractionQueueRepository(db_session)
        task = queue_repo.get_by_event_id(event.event_id)
        assert task is None

    def test_write_raw_event_idempotent(self, db_session: Session) -> None:
        """测试幂等性 (重复写入相同 event_id)"""
        service = IngestionService(db_session)
        event_id = uuid4()

        # 第一次写入
        event1, queued1 = service.write_raw_event(
            tenant_id="test-tenant",
            user_id="user-123",
            event_type="message",
            content={"text": "测试消息"},
            event_id=event_id,
        )

        # 第二次写入相同 event_id
        event2, queued2 = service.write_raw_event(
            tenant_id="test-tenant",
            user_id="user-123",
            event_type="message",
            content={"text": "测试消息"},
            event_id=event_id,
        )

        # 应该返回相同的事件
        assert event1.id == event2.id
        assert event1.event_id == event2.event_id

        # 对值得抽取的幂等事件也只能有一条队列记录。
        memorable_id = uuid4()
        for _ in range(2):
            service.write_raw_event(
                tenant_id="test-tenant",
                user_id="user-123",
                event_type="message",
                content={"text": "我住在上海"},
                event_id=memorable_id,
            )
        queue_repo = ExtractionQueueRepository(db_session)
        assert queue_repo.get_pending_count("user-123") == 2
        assert queue_repo.get_by_event_id(event_id) is not None
        assert queue_repo.get_by_event_id(memorable_id) is not None

    def test_write_raw_event_validation(self, db_session: Session) -> None:
        """测试参数验证"""
        service = IngestionService(db_session)

        # tenant_id 为空
        with pytest.raises(ValueError, match="tenant_id 不能为空"):
            service.write_raw_event(
                tenant_id="",
                user_id="user-123",
                event_type="message",
                content={"text": "测试"},
            )

        # user_id 为空
        with pytest.raises(ValueError, match="user_id 不能为空"):
            service.write_raw_event(
                tenant_id="test-tenant",
                user_id="",
                event_type="message",
                content={"text": "测试"},
            )

        # event_type 无效
        with pytest.raises(ValueError, match="event_type 必须是以下之一"):
            service.write_raw_event(
                tenant_id="test-tenant",
                user_id="user-123",
                event_type="invalid",
                content={"text": "测试"},
            )

        # content 为空
        with pytest.raises(ValueError, match="content 不能为空"):
            service.write_raw_event(
                tenant_id="test-tenant",
                user_id="user-123",
                event_type="message",
                content={},
            )


class TestExtractionClassifier:
    """测试分类器"""

    def test_should_extract_informative_content(self, db_session: Session) -> None:
        """测试应该抽取有信息量的内容"""
        classifier = ExtractionClassifier()
        raw_event_repo = RawEventRepository(db_session)

        test_cases = [
            "我喜欢喝拿铁",
            "我的名字叫张三",
            "明天下午 3 点有会议",
            "我住在北京",
            "我不喜欢香菜",
        ]

        for text in test_cases:
            event = raw_event_repo.create(
                event_id=uuid4(),
                tenant_id="test",
                user_id="user",
                event_type="message",
                content={"text": text},
            )
            assert classifier.should_extract(event), f"应该抽取: {text}"

    def test_user_text_reaches_semantic_extractor(self, db_session: Session) -> None:
        """前置门不凭固定词表丢弃用户文本。"""
        classifier = ExtractionClassifier()
        raw_event_repo = RawEventRepository(db_session)

        test_cases = [
            "好的",
            "收到",
            "ok",
            "👍",
            "谢谢",
            "嗯嗯",
        ]

        for text in test_cases:
            event = raw_event_repo.create(
                event_id=uuid4(),
                tenant_id="test",
                user_id="user",
                event_type="message",
                content={"text": text},
            )
            assert classifier.should_extract(event), f"应交给语义抽取器判断: {text}"

    def test_questions_reach_semantic_extractor(self, db_session: Session) -> None:
        """问题可能包含可记信息，不能由标点或疑问词提前过滤。"""
        classifier = ExtractionClassifier()
        raw_event_repo = RawEventRepository(db_session)

        test_cases = [
            "什么时候?",
            "在哪里?",
            "为什么?",
            "怎么办?",
        ]

        for text in test_cases:
            event = raw_event_repo.create(
                event_id=uuid4(),
                tenant_id="test",
                user_id="user",
                event_type="message",
                content={"text": text},
            )
            assert classifier.should_extract(event), f"应交给语义抽取器判断: {text}"

    def test_should_extract_questions_with_info(self, db_session: Session) -> None:
        """测试应该抽取包含信息的疑问句"""
        classifier = ExtractionClassifier()
        raw_event_repo = RawEventRepository(db_session)

        # 包含偏好信息的疑问句
        event = raw_event_repo.create(
            event_id=uuid4(),
            tenant_id="test",
            user_id="user",
            event_type="message",
            content={"text": "我喜欢咖啡,你呢?"},
        )
        assert classifier.should_extract(event)


class TestMemoryExtractor:
    """测试 LLM 抽取器"""

    @patch("mnemos.core.ingestion.extractor.OpenAI")
    def test_extract_preferences(self, mock_openai_class: Mock, db_session: Session) -> None:
        """测试抽取偏好"""
        # Mock OpenAI 响应
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        '{"memories": [{"memory_type": "preference", '
                        '"content": "用户喜欢喝拿铁,不加糖", "confidence": 0.9}]}'
                    )
                )
            )
        ]
        mock_response.usage.total_tokens = 100
        mock_client.chat.completions.create.return_value = mock_response

        # 创建测试事件
        raw_event_repo = RawEventRepository(db_session)
        event = raw_event_repo.create(
            event_id=uuid4(),
            tenant_id="test",
            user_id="user",
            event_type="message",
            content={"role": "user", "text": "我喜欢喝拿铁,不加糖"},
        )

        # 抽取
        item = ExtractedMemory(memory_type="preference", content="用户喜欢喝拿铁,不加糖", confidence=.9)
        review = reviewed_payload([item], [decision(event)])
        review['memories'][0]['semantic_decision']['evidence'] = [{'source_index': 0, 'role': 'fact'}]
        mock_client.chat.completions.create.side_effect = [
            response({"memories": [item.model_dump()]}),
            response(review),
        ]
        extractor = MemoryExtractor(api_key="test-key")
        result = extractor.extract(event)

        assert len(result.memories) == 1
        assert result.memories[0].memory_type == "preference"
        assert "拿铁" in result.memories[0].content
        assert result.memories[0].confidence == 0.9
        assert result.semantic_review_attempts == 1
        assert mock_client.chat.completions.create.call_count == 2

    @patch("mnemos.core.ingestion.extractor.OpenAI")
    def test_extract_no_memories(self, mock_openai_class: Mock, db_session: Session) -> None:
        """测试没有抽取到记忆"""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content='{"memories": []}'))
        ]
        mock_response.usage.total_tokens = 50
        mock_client.chat.completions.create.return_value = mock_response

        raw_event_repo = RawEventRepository(db_session)
        event = raw_event_repo.create(
            event_id=uuid4(),
            tenant_id="test",
            user_id="user",
            event_type="message",
            content={"text": "好的"},
        )

        mock_client.chat.completions.create.side_effect = [
            response({"memories": []}),
            response(reviewed_payload([], [], draft_count=0)),
        ]
        extractor = MemoryExtractor(api_key="test-key")
        result = extractor.extract(event)

        assert len(result.memories) == 0
        assert result.semantic_review_attempts == 1
        assert mock_client.chat.completions.create.call_count == 2


class TestConflictDetector:
    """测试冲突检测器"""

    def test_detect_conflicts(self, db_session: Session) -> None:
        """测试检测冲突"""
        # 为两条相似的记忆返回相似的 embedding，不访问外部模型 API。
        embedding1 = [0.1] * 3072
        embedding2 = [0.11] * 3072  # 非常相似
        embedding_service = Mock()
        embedding_service.generate_embeddings_batch.return_value = [embedding2, embedding1]

        # 创建旧记忆
        memory_repo = StructuredMemoryRepository(db_session)
        old_memory = memory_repo.create(
            memory_id=uuid4(),
            tenant_id="test",
            user_id="user",
            memory_type="preference",
            content="用户喜欢喝美式咖啡",
            structured_data={
                "subject": "user",
                "attribute": "favorite_coffee",
                "value": "美式咖啡",
                "polarity": "positive",
                "cardinality": "single",
            },
            source_event_ids=[uuid4()],
        )
        db_session.commit()

        # 创建新记忆
        new_memory = StructuredMemory(
            tenant_id="test",
            user_id="user",
            agent_id="default",
            memory_type="preference",
            content="用户喜欢喝拿铁",
            structured_data={
                "subject": "user",
                "attribute": "favorite_coffee",
                "value": "拿铁",
                "polarity": "positive",
                "cardinality": "single",
            },
            source_event_ids=[uuid4()],
        )

        # 检测冲突
        assert old_memory.agent_id == new_memory.agent_id
        detector = ConflictDetector(db_session, embedding_service=embedding_service)
        conflicts = detector.detect_conflicts(
            new_memory, "test", "user", target_memory_id=old_memory.id
        )

        # 应该检测到冲突
        assert len(conflicts) > 0
        assert conflicts[0].id == old_memory.id

    def test_resolve_conflict(self, db_session: Session) -> None:
        """测试解决冲突"""
        # 创建旧记忆
        memory_repo = StructuredMemoryRepository(db_session)
        old_memory = memory_repo.create(
            memory_id=uuid4(),
            tenant_id="test",
            user_id="user",
            memory_type="preference",
            content="用户喜欢喝美式咖啡",
            source_event_ids=[uuid4()],
        )
        db_session.commit()

        # 创建新记忆
        new_memory = memory_repo.create(
            memory_id=uuid4(),
            tenant_id="test",
            user_id="user",
            memory_type="preference",
            content="用户喜欢喝拿铁",
            source_event_ids=[uuid4()],
        )
        db_session.commit()

        # 解决冲突
        detector = ConflictDetector(db_session, embedding_service=Mock())
        detector.resolve_conflict(old_memory, new_memory)
        db_session.commit()

        # 验证冲突链路
        db_session.refresh(old_memory)
        db_session.refresh(new_memory)

        assert old_memory.valid_to is not None  # 旧记忆已失效
        assert old_memory.superseded_by_id == new_memory.id
        assert new_memory.supersedes_id == old_memory.id
        assert new_memory.valid_to is None  # 新记忆仍然有效
