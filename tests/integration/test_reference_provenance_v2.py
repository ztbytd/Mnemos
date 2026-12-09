"""Offline model responses, real guarded PostgreSQL provenance and atomic versions."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.retrieval.evidence import EvidenceAssembler, render_evidence_context
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import TemporalFocus
from mnemos.core.retrieval.service import RecallService
from tests.semantic_fixtures import (
    NOW,
    decision,
    event,
    extractor,
    memory,
    response,
    reviewed_payload,
)
from tests.unit.test_reference_evidence_regressions import selection, support_check


async def seed(session):
    original = event("炖锅的锅盖裂了，还没买新的。", when=NOW - timedelta(days=1))
    source = event("新锅盖已经买到，尺寸也合适。")
    broken = memory(
        None,
        "炖锅锅盖裂了",
        original,
        structured_data={"subject": "炖锅的锅盖", "attribute": "状况", "value": "裂了"},
    )
    pending = memory(
        None,
        "还没买新的炖锅锅盖",
        original,
        structured_data={"subject": "用户", "attribute": "购买替换锅盖", "value": "新的炖锅锅盖"},
    )
    session.add_all([original, source, broken, pending])
    await session.flush()
    return original, source, broken, pending


@pytest.mark.asyncio
async def test_review_storage_and_original_delivery_preserve_actual_dependency(async_db_session):
    original, source, broken, pending = await seed(async_db_session)
    unrelated = event("旧记录中还有独立的采购预算。", when=NOW - timedelta(days=2))
    async_db_session.add(unrelated)
    await async_db_session.flush()
    pending.source_event_ids = [original.event_id, unrelated.event_id]
    item = ExtractedMemory(
        memory_type="fact",
        content="炖锅的新锅盖买到了，尺寸合适。",
        operation="replace",
        target_memory_id=pending.id,
        context_memory_ids=[pending.id],
    )
    review = decision(
        source, identity="context", premises=[(pending, original)], target=(pending, original)
    )
    service = extractor({"memories": [item.model_dump()]}, reviewed_payload(
        [item], [review], context=[broken, pending], originals=[original, unrelated]))
    result = await service.extract_async(source, [broken, pending], source_events=[original, unrelated])
    embeddings = SimpleNamespace(
        generate_embeddings_batch_async=AsyncMock(
            side_effect=lambda texts: [[0.1] * 3072 for _ in texts]
        )
    )
    saved = await MemoryPersistenceService(
        async_db_session, embedding_service=embeddings
    ).store_async(
        result.memories,
        source_event_id=source.event_id,
        tenant_id="tenant",
        user_id="user",
        agent_id="agent",
        current_memories=[broken, pending],
    )
    await async_db_session.flush()
    assert len(saved) == 1 and saved[0].supersedes_id == pending.id
    assert pending.valid_to is not None and broken.valid_to is None
    assert saved[0].source_event_ids == [source.event_id, original.event_id]
    originals = await RecallService(async_db_session)._review_selector_sources_async(
        [(saved[0], 1)], "tenant", "user", "agent", NOW
    )
    output = selection((saved[0].id,))
    output["support_checks"] = [support_check(saved[0].id, source)]
    output["support_checks"][0]["evidence_quotes"].append(
        {
            "memory_id": saved[0].id,
            "event_id": str(original.event_id),
            "quote": original.content["text"],
        }
    )
    provider = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=response(output)))
        )
    )
    selected, status = await EvidenceSelector(
        async_client=provider, model="offline-test"
    ).select_async(
        "炖锅新锅盖买到了吗？", None, TemporalFocus.CURRENT, [(saved[0], 1)], set(), originals
    )
    assert status == "selected"
    assembler = EvidenceAssembler(async_db_session)
    evidence = await assembler.assemble_async(selected)
    evidence = await assembler.attach_source_events_async(
        evidence, "tenant", "user", "agent", as_of=NOW
    )
    rendered = render_evidence_context(evidence, include_l0=True, as_of=NOW)
    assert source.content["text"] in rendered and original.content["text"] in rendered


@pytest.mark.asyncio
async def test_unreviewed_update_cannot_embed_or_close_old_version(async_db_session):
    _, source, broken, pending = await seed(async_db_session)
    item = ExtractedMemory(
        memory_type="fact", content="新锅盖买到了", operation="replace", target_memory_id=pending.id
    )
    embeddings = SimpleNamespace(generate_embeddings_batch_async=AsyncMock())
    with pytest.raises(ValueError, match="语义复核"):
        await MemoryPersistenceService(async_db_session, embedding_service=embeddings).store_async(
            [item],
            source_event_id=source.event_id,
            tenant_id="tenant",
            user_id="user",
            agent_id="agent",
            current_memories=[broken, pending],
        )
    embeddings.generate_embeddings_batch_async.assert_not_awaited()
    assert pending.valid_to is None and broken.valid_to is None


@pytest.mark.asyncio
async def test_resolved_prerequisite_retracts_only_its_old_restriction(async_db_session):
    original = event("Parts awaiting inspection; assembly cannot proceed.", when=NOW-timedelta(days=1))
    fault_source = event("The assembly line has an independent fault.", when=NOW-timedelta(days=2))
    source = event("Inspection finished; the parts were handed to assembly.")
    pending = memory(None, "Parts awaiting inspection", original)
    restricted = memory(None, "Assembly cannot proceed", original)
    fault = memory(None, "Independent assembly line fault", fault_source)
    async_db_session.add_all([original, fault_source, source, pending, restricted, fault])
    await async_db_session.flush()
    items = [
        ExtractedMemory(memory_type="fact", content="Inspection finished.", operation="replace", target_memory_id=pending.id),
        ExtractedMemory(memory_type="fact", content="Assembly cannot proceed.", operation="retract", target_memory_id=restricted.id),
        ExtractedMemory(memory_type="event", content="The parts were handed to assembly."),
    ]
    context, originals = [pending, restricted, fault], [original, fault_source]
    payload = reviewed_payload(items, [decision(source, target=(pending, original)),
                                       decision(source, target=(restricted, original)), decision(source)],
                               context=context, originals=originals)
    service = extractor({"memories": [items[0].model_dump()]}, payload)
    result = await service.extract_async(source, context, source_events=originals)
    embeddings = SimpleNamespace(generate_embeddings_batch_async=AsyncMock(
        side_effect=lambda texts: [[0.1]*3072 for _ in texts]))
    saved = await MemoryPersistenceService(async_db_session, embedding_service=embeddings).store_async(
        result.memories, source_event_id=source.event_id, tenant_id="tenant", user_id="user", agent_id="agent",
        current_memories=context)
    await async_db_session.flush()
    assert len(saved) == 2 and saved[0].supersedes_id == pending.id
    assert pending.valid_to is not None and restricted.valid_to is not None
    assert restricted.superseded_by_id is None and fault.valid_to is None
    assert all(item.content != restricted.content for item in saved)


@pytest.mark.asyncio
async def test_failed_derived_extraction_preserves_l0_and_failed_queue(
    async_db_session, monkeypatch
):
    from sqlalchemy import select

    from evaluation.datasets.base import WriteEvent
    from evaluation.runner import EvaluationRunner
    from mnemos.core.ingestion.service import IngestionService
    from mnemos.storage.models import ExtractionQueue, RawEvent, StructuredMemory

    monkeypatch.setattr(
        "evaluation.runner.MemoryExtractor",
        lambda: SimpleNamespace(
            extract_async=AsyncMock(side_effect=ValueError("synthetic semantic review failure"))
        ),
    )
    ingestion = IngestionService(async_db_session)
    runner = EvaluationRunner(ingestion, SimpleNamespace(), sync_extract=True)
    write = WriteEvent(
        "offline-transaction-test",
        "tenant",
        "user",
        None,
        "message",
        {"role": "user", "text": "原始事实必须保留。"},
        None,
        NOW,
    )
    with pytest.raises(ValueError, match="synthetic semantic review failure"):
        await runner._run_write_phase([write], 0, False)
    originals = (await async_db_session.execute(select(RawEvent))).scalars().all()
    queues = (await async_db_session.execute(select(ExtractionQueue))).scalars().all()
    facts = (await async_db_session.execute(select(StructuredMemory))).scalars().all()
    assert len(originals) == 1 and originals[0].content == write.content
    assert len(queues) == 1 and queues[0].status == "failed"
    assert facts == []
