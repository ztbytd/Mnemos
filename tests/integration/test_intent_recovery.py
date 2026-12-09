"""Recover old facts through real PostgreSQL/vector/L0 paths, mocking model calls only."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from mnemos.core.chat.service import ChatService
from mnemos.core.retrieval.intent import IntentClassifier
from mnemos.core.retrieval.service import RecallService
from mnemos.storage.models import RawEvent, StructuredMemory
from mnemos.storage.repositories.vector_memories import VectorMemoryRepository
from mnemos.utils.embedding import EmbeddingService
from tests.integration.test_recall_pipeline import controlled_selector
from evaluation.runner import recall_options_for_mode


def classifier(reply, asynchronous):
    call = AsyncMock() if asynchronous else Mock()
    if reply == 'outage':
        call.side_effect = RuntimeError('simulated provider unavailable')
    else:
        call.return_value = SimpleNamespace(usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content=reply))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
    return IntentClassifier(**{'async_client' if asynchronous else 'client': client})


def seed(session, confidence):
    now = datetime(2026, 5, 2, tzinfo=UTC)
    memories = []
    for index, (text, tenant, user, agent) in enumerate([
        ('晚餐原来约在七点开席。', 'recovery', 'user', 'default'),
        ('晚餐后来改为六点半开席。', 'recovery', 'user', 'default'),
        ('晚餐原来约在九点开席。', 'other', 'user', 'default'),
        ('晚餐原来约在十点开席。', 'recovery', 'other', 'default'),
        ('晚餐原来约在十一点开席。', 'recovery', 'user', 'other'),
    ]):
        event = RawEvent(event_id=uuid4(), tenant_id=tenant, user_id=user, agent_id=agent,
                         event_type='message', content={'role':'user','text':text},
                         created_at=now-timedelta(days=2))
        session.add(event)
        memory = StructuredMemory(tenant_id=tenant, user_id=user, agent_id=agent,
                                  memory_type='fact', content=text, confidence=confidence,
                                  source_event_ids=[event.event_id],
                                  created_at=now-timedelta(days=2), valid_from=now-timedelta(days=2),
                                  valid_to=now-timedelta(days=1) if index == 0 else None)
        session.add(memory)
        memories.append(memory)
    return memories, now


def check_result(rows, intent, old):
    assert [row.memory.id for row in rows] == [old.id]
    assert rows[0].source_events[0].content['text'] == old.content
    prompt, _ = ChatService.__new__(ChatService)._build_system_prompt(rows, intent=intent)
    assert old.content in prompt and 'L0 原始事件' in prompt
    assert str(old.source_event_ids[0]) in prompt
    assert '九点' not in prompt and '十点' not in prompt and '十一点' not in prompt


@pytest.mark.parametrize('reply', ['{}', '', 'outage'])
@pytest.mark.parametrize('confidence', [.99, .6])
def test_sync_failure_delivers_superseded_fact_and_original(db_session, monkeypatch, reply, confidence):
    memories, now = seed(db_session, confidence)
    db_session.flush()
    repo = VectorMemoryRepository(db_session)
    for memory in memories:
        repo.create(memory_id=memory.id, tenant_id=memory.tenant_id, user_id=memory.user_id,
                    embedding=[.1]*3072)
    db_session.commit()
    monkeypatch.setattr(EmbeddingService, 'generate_embedding', Mock(return_value=[.1]*3072))
    service = RecallService(db_session)
    service.intent_classifier = classifier(reply, False)
    controlled_selector(service, [memories[0].id])
    rows, intent, _ = service.recall('改时间之前，晚餐几点开席？', 'recovery', 'user',
                                    as_of=now, token_budget=10000, complete_selected_evidence=True)
    check_result(rows, intent, memories[0])


@pytest.mark.asyncio
@pytest.mark.parametrize('reply', ['{}', '', 'outage'])
@pytest.mark.parametrize('confidence', [.99, .6])
async def test_async_failure_delivers_superseded_fact_and_original(async_db_session, monkeypatch, reply, confidence):
    memories, now = seed(async_db_session, confidence)
    await async_db_session.flush()
    repo = VectorMemoryRepository(async_db_session)
    for memory in memories:
        await repo.create_async(memory_id=memory.id, tenant_id=memory.tenant_id, user_id=memory.user_id,
                                embedding=[.1]*3072)
    await async_db_session.commit()
    monkeypatch.setattr(EmbeddingService, 'generate_embedding_async', AsyncMock(return_value=[.1]*3072))
    service = RecallService(async_db_session)
    service.intent_classifier = classifier(reply, True)
    controlled_selector(service, [memories[0].id])
    trace = {}
    rows, intent, _ = await service.recall_async('改动前的开席时间是什么？', 'recovery', 'user',
                                                as_of=now, token_budget=10000, diagnostics=trace,
                                                complete_selected_evidence=True)
    check_result(rows, intent, memories[0])
    assert set(trace['raw_ranked_candidate_ids']) == {m.id for m in memories[:2]}
    assert trace['intent_classification']['status'] == 'fallback'
    assert trace['intent_classification']['reason'] == ('provider_error' if reply == 'outage' else 'invalid_response')


def test_no_intent_sync_delivers_old_fact_with_l0_without_classifier(db_session, monkeypatch):
    memories, now = seed(db_session, .99)
    db_session.flush()
    repo = VectorMemoryRepository(db_session)
    for memory in memories:
        repo.create(memory_id=memory.id, tenant_id=memory.tenant_id, user_id=memory.user_id,
                    embedding=[.1]*3072)
    db_session.commit()
    monkeypatch.setattr(EmbeddingService, 'generate_embedding', Mock(return_value=[.1]*3072))
    service = RecallService(db_session, **recall_options_for_mode('no_intent'))
    assert service.intent_classifier is None and service.intent_router is None
    controlled_selector(service, [memories[0].id])
    rows, intent, _ = service.recall('改动前的开席时间是什么？', 'recovery', 'user',
                                    as_of=now, complete_selected_evidence=True)
    check_result(rows, intent, memories[0])


@pytest.mark.asyncio
async def test_no_intent_async_delivers_old_fact_with_l0_without_classifier(async_db_session, monkeypatch):
    memories, now = seed(async_db_session, .99)
    await async_db_session.flush()
    repo = VectorMemoryRepository(async_db_session)
    for memory in memories:
        await repo.create_async(memory_id=memory.id, tenant_id=memory.tenant_id, user_id=memory.user_id,
                                embedding=[.1]*3072)
    await async_db_session.commit()
    monkeypatch.setattr(EmbeddingService, 'generate_embedding_async', AsyncMock(return_value=[.1]*3072))
    service = RecallService(async_db_session, **recall_options_for_mode('no_intent'))
    assert service.intent_classifier is None and service.intent_router is None
    controlled_selector(service, [memories[0].id])
    trace = {}
    rows, intent, _ = await service.recall_async('改动前的开席时间是什么？', 'recovery', 'user',
                                                as_of=now, diagnostics=trace,
                                                complete_selected_evidence=True)
    check_result(rows, intent, memories[0])
    assert set(trace['raw_ranked_candidate_ids']) == {m.id for m in memories[:2]}
