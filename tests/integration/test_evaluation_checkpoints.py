"""Offline model responses with real PostgreSQL/API checkpoint transactions."""

import copy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from evaluation.datasets.base import EvaluationDataset, Query, ScenarioType, WriteEvent
from evaluation.runner import EvaluationRunner
from mnemos.api.routes import evaluation as routes
from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.storage.models import EvaluationRun, ExtractionQueue, RawEvent, StructuredMemory
from mnemos.utils.model_usage import record_model_usage
from tests.semantic_fixtures import NOW, decision, event, extractor, memory, response, reviewed_payload
from tests.unit.test_draft_recovery_checkpoint import query_result


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_succeeds", [False, True])
@pytest.mark.parametrize("fault", ["equal", "reversed", "disposition_list", "disposition_object"])
async def test_api_keeps_answers_and_atomic_memory_versions_after_bad_draft(
    async_db_engine, monkeypatch, recovery_succeeds, fault,
):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "AsyncSessionLocal", factory)
    run_id = str(uuid4())
    dataset = EvaluationDataset("generic-recovery", "1", "offline transaction test", [
        WriteEvent("w0", "tenant", "user", None, "message", {"role": "assistant", "text": "Acknowledged."}, None, NOW),
        WriteEvent("w1", "tenant", "user", None, "message", {"role": "user", "text": "The parcel has arrived."}, None,
                   NOW + timedelta(days=1)),
    ], [Query(f"q{i}", "tenant", "user", "What is recorded?", [], ScenarioType.UPDATE, None,
              as_of=NOW + timedelta(days=i)) for i in range(2)])
    monkeypatch.setattr(routes, "_load_dataset", lambda _: dataset)
    scoped = routes.DatasetLoader.namespace_for_run(dataset, run_id)
    original = event("The parcel is still awaiting delivery.", when=NOW - timedelta(days=1),
                     tenant_id=scoped.write_events[0].tenant_id, user_id="user", agent_id="frontend-chat")
    old = memory(None, original.content["text"], original)
    async with factory() as session:
        session.add_all([original, old, EvaluationRun(run_id=run_id, dataset=dataset.name, mode="full", status="running")])
        await session.commit()
        old_id = old.id

    checkpoints = []
    real_checkpoint = routes._save_eval_checkpoint

    async def inspected_checkpoint(identifier, result):
        # Inspect through another connection to prove this is durable, not an
        # in-memory list and not a commit of the ingestion session's savepoint.
        await real_checkpoint(identifier, result)
        async with factory() as session:
            stored = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == identifier))
            checkpoints.append(copy.deepcopy(stored.result))
            assert stored.status == "running"
            assert stored.result["execution"]["partial"]

    monkeypatch.setattr(routes, "_save_eval_checkpoint", inspected_checkpoint)

    async def recall(self, queries, *_):
        record_model_usage(kind="chat", prompt_tokens=20, completion_tokens=10)
        return [query_result(queries[0])]

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)
    sdk_calls = []

    class OfflineExtraction:
        async def extract_async(self, source, current_memories=(), **kwargs):
            target = next(item for item in current_memories if item.id == old_id)
            item = ExtractedMemory(memory_type="event", content="The parcel has arrived.", operation="replace",
                                   target_memory_id=target.id)
            raw = item.model_dump(mode="json")
            raw.update(event_time_from=NOW.isoformat(),
                       event_time_to=(NOW if fault == "equal" else NOW - timedelta(days=1)).isoformat())
            good = reviewed_payload([item], [decision(source, target=(target, original))],
                                    context=current_memories, originals=kwargs.get("source_events", []))
            bad = copy.deepcopy(good)
            if fault.startswith("disposition_"):
                bad["draft_coverage"][0]["disposition"] = [] if fault == "disposition_list" else {}
            else:
                bad["memories"][0].update(event_time_from=raw["event_time_from"], event_time_to=raw["event_time_to"])
            service = extractor({"memories": [raw]}, good if recovery_succeeds else bad)
            if not recovery_succeeds:
                service.async_client.chat.completions.create.side_effect = [response({"memories": [raw]}), response(bad), response(bad)]
            sdk_calls.append(service.async_client.chat.completions.create)
            return await service.extract_async(source, current_memories, **kwargs)

    monkeypatch.setattr("evaluation.runner.MemoryExtractor", OfflineExtraction)
    embeddings = SimpleNamespace(generate_embeddings_batch_async=AsyncMock(
        side_effect=lambda texts: [[0.1] * 3072 for _ in texts]))
    monkeypatch.setattr("evaluation.runner.MemoryPersistenceService",
                        lambda session: MemoryPersistenceService(session, embedding_service=embeddings))
    await routes._run_eval(run_id, dataset.name, 0)

    async with factory() as session:
        stored = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        assert stored.status == ("completed" if recovery_succeeds else "failed")
        assert stored.result["execution"]["partial"] != recovery_succeeds
        assert len(stored.result["query_results"]) == (2 if recovery_succeeds else 1)
        assert stored.result["query_results"][0]["answer"] == "A supported answer [M1]."
        assert stored.result["query_results"][0]["delivered_l0_sources"] == {"source": ["Original source."]}
        assert any(len(checkpoint["query_results"]) == 1 for checkpoint in checkpoints)
        assert stored.result["cost"]["total_llm_calls"] == 4
        assert stored.result["cost"]["total_input_tokens"] == (60 if recovery_succeeds else 50)
        assert sdk_calls[0].call_count == (2 if recovery_succeeds else 3)
        current_old = await session.get(StructuredMemory, old_id)
        sources = (await session.execute(select(RawEvent))).scalars().all()
        failed_source = next(source for source in sources if source.content == dataset.write_events[1].content)
        new_facts = (await session.execute(select(StructuredMemory).where(
            StructuredMemory.source_event_ids.contains([failed_source.event_id])))).scalars().all()
        queue = await session.scalar(select(ExtractionQueue).where(ExtractionQueue.event_id == failed_source.event_id))
        assert len(sources) == 3  # Seed + both real L0 writes.
        assert stored.result["execution"]["committed_writes"] == len(sources) - 1
        assert stored.summary["execution"]["committed_writes"] == 2
        if recovery_succeeds:
            assert stored.error is None and queue.status == "completed"
            assert current_old.valid_to is not None and len(new_facts) == 1
        else:
            expected_error = "草稿覆盖结构无效" if fault.startswith("disposition_") else "结束时间"
            assert expected_error in stored.error and queue.status == "failed"
            assert current_old.valid_to is None and new_facts == []
            outputs = stored.result["execution"]["extraction_outputs"]
            assert len(outputs) == 3 and all(output["validation_errors"] for output in outputs)
            assert outputs[0]["source_event_id"] == str(failed_source.event_id)
            if fault.startswith("disposition_"):
                assert all(output["validation_errors"][0]["type"] == "ValueError" for output in outputs[1:])
                assert all('"disposition":' in output["output"] for output in outputs[1:])
            assert "event_time_to" in outputs[0]["output"]
            import json
            raw_draft = json.loads(outputs[0]["output"])["memories"][0]
            assert raw_draft["event_time_from"] == NOW.isoformat()
            assert raw_draft["event_time_to"] == (NOW if fault == "equal" else NOW - timedelta(days=1)).isoformat()
            assert stored.summary["execution"]["partial"]
            assert "extraction_outputs" not in stored.summary["execution"]


@pytest.mark.asyncio
async def test_checkpoint_transaction_does_not_commit_uncommitted_ingestion(async_db_engine, monkeypatch):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "AsyncSessionLocal", factory)
    run_id = str(uuid4())
    async with factory() as session:
        session.add(EvaluationRun(run_id=run_id, dataset="synthetic", status="running", mode="full"))
        await session.commit()
    async with factory() as ingestion_session:
        raw = event("Uncommitted source")
        ingestion_session.add(raw)
        await ingestion_session.flush()
        runner = EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")
        runner._dataset = EvaluationDataset("synthetic", "1", "", [], [])
        await routes._save_eval_checkpoint(run_id, runner._snapshot("running"))
        async with factory() as observer:
            assert await observer.scalar(select(RawEvent).where(RawEvent.event_id == raw.event_id)) is None
        await ingestion_session.rollback()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_failure", ["checkpoint", "dataset"])
async def test_failure_before_any_answer_is_never_marked_completed(async_db_engine, monkeypatch, initial_failure):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "AsyncSessionLocal", factory)
    run_id = str(uuid4())
    async with factory() as session:
        session.add(EvaluationRun(run_id=run_id, dataset="synthetic", mode="history_concat", status="running"))
        await session.commit()
    dataset = EvaluationDataset("synthetic", "1", "", [], [
        Query("q0", "tenant", "user", "Any record?", [], ScenarioType.SIMPLE_RECALL, None)])
    if initial_failure == "dataset":
        def invalid_dataset(_):
            raise ValueError("Synthetic dataset load failure")
        monkeypatch.setattr(routes, "_load_dataset", invalid_dataset)
    else:
        monkeypatch.setattr(routes, "_load_dataset", lambda _: dataset)
        monkeypatch.setattr(routes, "_save_eval_checkpoint", AsyncMock(side_effect=OSError("Synthetic disk failure")))
    await routes._run_eval(run_id, "synthetic", 0)
    async with factory() as session:
        stored = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        assert stored.status == "failed" and stored.error
        if initial_failure == "checkpoint":
            assert stored.result["execution"]["partial"]
            assert stored.result["query_results"] == []
            assert stored.result["cost"]["total_llm_calls"] == 0
