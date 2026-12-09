"""Five-user replays and failure checkpoints against dedicated PostgreSQL."""

import asyncio
import copy
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from evaluation.datasets.base import EvaluationDataset, Query, ScenarioType, WriteEvent
from evaluation.runner import EvaluationRunner
from mnemos.api.routes import evaluation as routes
from mnemos.storage.models import EvaluationRun, ExtractionQueue, RawEvent
from mnemos.utils.model_usage import record_extraction_output, record_model_usage
from tests.semantic_fixtures import NOW
from tests.unit.test_draft_recovery_checkpoint import query_result


def dataset(users=10, extraction=False):
    events, queries = [], []
    for index in range(users):
        user = f"u{index}"
        for day in range(2):
            events.append(WriteEvent(f"{user}-w{day}", "tenant", user, None, "message",
                                     {"role": "user" if day and extraction else "assistant",
                                      "text": f"Recorded event {user} {day}"}, None,
                                     NOW + timedelta(days=day)))
            queries.append(Query(f"{user}-q{day}", "tenant", user, "What is recorded?", [],
                                 ScenarioType.UPDATE, None, as_of=NOW + timedelta(days=day)))
    return EvaluationDataset("generic-concurrent-api", "1", "offline API scheduling fixture", events, queries)


@pytest.mark.asyncio
async def test_five_users_have_independent_sessions_and_durable_monotone_results(async_db_engine, monkeypatch):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "AsyncSessionLocal", factory)
    data = dataset()
    monkeypatch.setattr(routes, "_load_dataset", lambda _: data)
    run_id = str(uuid4())
    async with factory() as session:
        session.add(EvaluationRun(run_id=run_id, dataset=data.name, mode="full", status="running"))
        await session.commit()

    active, peak, gate, sessions = 0, 0, asyncio.Event(), {}
    checkpoints = []
    original_checkpoint = routes._save_eval_checkpoint

    async def checkpoint(identifier, result):
        await original_checkpoint(identifier, result)
        async with factory() as observer:
            stored = await observer.scalar(select(EvaluationRun).where(EvaluationRun.run_id == identifier))
            checkpoints.append(copy.deepcopy(stored.result))
            assert stored.status == "running"

    monkeypatch.setattr(routes, "_save_eval_checkpoint", checkpoint)

    async def recall(self, queries, *_):
        nonlocal active, peak
        query = queries[0]
        sessions.setdefault(query.user_id, self.ingestion_service.session)
        assert sessions[query.user_id] is self.ingestion_service.session
        assert len({id(value) for value in sessions.values()}) == len(sessions)
        active += 1
        peak = max(peak, active)
        if active == 5:
            gate.set()
        await gate.wait()
        rows = (await self.ingestion_service.session.execute(select(RawEvent).where(
            RawEvent.tenant_id == query.tenant_id, RawEvent.user_id == query.user_id,
        ).order_by(RawEvent.created_at))).scalars().all()
        expected = (query.as_of - NOW).days + 1
        assert len(rows) == expected and all(row.created_at <= query.as_of for row in rows)
        result = query_result(query)
        result.answer = " | ".join(row.content["text"] for row in rows)
        result.recalled_source_event_ids = [[self.source_event_ids[str(row.event_id)]] for row in rows]
        result.delivered_l0_sources = {str(row.event_id): [row.content["text"]] for row in rows}
        record_model_usage(kind="chat", prompt_tokens=10 + int(query.user_id[1:]), completion_tokens=4)
        self.recall_latencies.append(result.latency_ms)
        active -= 1
        return [result]

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)
    await asyncio.wait_for(routes._run_eval(run_id, data.name, 0), 20)
    async with factory() as session:
        stored = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        sources = (await session.execute(select(RawEvent))).scalars().all()
        assert stored.status == "completed", stored.error
        assert peak == 5 and active == 0
        assert len(sessions) == 10 and len(sources) == 20
        assert stored.result["execution"]["committed_writes"] == 20
        assert stored.result["execution"]["user_concurrency"] == 5
        assert stored.summary["execution"]["user_concurrency"] == 5
        assert stored.result["cost"]["total_llm_calls"] == 20
        assert stored.result["cost"]["total_input_tokens"] == 290
        assert [row["query_id"] for row in stored.result["query_results"]] == [q.query_id for q in data.queries]
        for field in ("committed_writes", "processed_queries"):
            counts = [snapshot["execution"][field] for snapshot in checkpoints]
            assert counts == sorted(counts)
        assert checkpoints[-1]["execution"]["processed_queries"] == 20


@pytest.mark.asyncio
async def test_failed_extraction_drains_peer_commits_and_persists_original_response(async_db_engine, monkeypatch):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "AsyncSessionLocal", factory)
    data = dataset(3, extraction=True)
    monkeypatch.setattr(routes, "_load_dataset", lambda _: data)
    run_id = str(uuid4())
    async with factory() as session:
        session.add(EvaluationRun(run_id=run_id, dataset=data.name, mode="full", status="running"))
        await session.commit()
    first_answers, answer_gate = set(), asyncio.Event()
    extraction_started, extraction_gate = set(), asyncio.Event()
    finish_peers = asyncio.Event()
    original_checkpoint = routes._save_eval_checkpoint
    checkpoints = []

    async def checkpoint(identifier, result):
        await original_checkpoint(identifier, result)
        checkpoints.append(copy.deepcopy(result))
        if result["execution"].get("failures"):
            finish_peers.set()

    monkeypatch.setattr(routes, "_save_eval_checkpoint", checkpoint)

    async def recall(self, queries, *_):
        query = queries[0]
        first_answers.add(query.user_id)
        if len(first_answers) == 3:
            answer_gate.set()
        await answer_gate.wait()
        assert query.query_id.endswith("q0")
        record_model_usage(kind="chat", prompt_tokens=20, completion_tokens=10)
        return [query_result(query)]

    class Extractor:
        async def extract_async(self, source, **kwargs):
            extraction_started.add(source.user_id)
            if len(extraction_started) == 3:
                extraction_gate.set()
            await extraction_gate.wait()
            if source.user_id != "u0":
                await finish_peers.wait()
            record_model_usage(kind="extraction_review", prompt_tokens=17, completion_tokens=5)
            record_extraction_output(kind="extraction_review", source_event_id=str(source.event_id),
                                     output=f"original-response-{source.user_id}",
                                     validation_errors=[{"type": "ValueError", "message": "generic invalid result"}]
                                     if source.user_id == "u0" else [])
            if source.user_id == "u0":
                raise ValueError("generic invalid result")
            return SimpleNamespace(memories=[])

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)
    monkeypatch.setattr("evaluation.runner.MemoryExtractor", Extractor)
    await asyncio.wait_for(routes._run_eval(run_id, data.name, 0), 20)
    async with factory() as session:
        stored = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        sources = (await session.execute(select(RawEvent))).scalars().all()
        queues = (await session.execute(select(ExtractionQueue))).scalars().all()
        assert stored.status == "failed" and stored.error == "generic invalid result"
        assert len(sources) == 6 and stored.result["execution"]["committed_writes"] == 6
        assert len(stored.result["query_results"]) == 3
        assert stored.result["cost"]["total_llm_calls"] == 6
        assert stored.result["cost"]["total_input_tokens"] == 111
        assert sorted(queue.status for queue in queues) == ["completed", "completed", "failed"]
        failures = stored.result["execution"]["failures"]
        assert len(failures) == 1 and failures[0]["user_id"] == "u0"
        assert failures[0]["extraction_outputs"][0]["output"] == "original-response-u0"
        assert all(row["status"] in {"failed", "stopped"} for row in stored.result["execution"]["user_progress"])
        assert checkpoints[-1]["execution"]["committed_writes"] == 6
        assert checkpoints[-1]["cost"]["total_llm_calls"] == 6


@pytest.mark.asyncio
async def test_run_admission_prevents_concurrent_runs_across_sessions(async_db_engine, monkeypatch):
    factory = async_sessionmaker(async_db_engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "_load_dataset", lambda _: dataset(1))

    async def submit():
        async with factory() as session:
            tasks = BackgroundTasks()
            try:
                result = await routes.create_eval_run(routes.EvalRunRequest(dataset="synthetic"), tasks, session)
            except HTTPException as error:
                assert error.status_code == 409
                return None
            assert result["user_concurrency"] == 5
            assert len(tasks.tasks) == 1 and tasks.tasks[0].args[-1] == 5
            return result["run_id"]

    submitted = await asyncio.gather(submit(), submit())
    assert sum(value is not None for value in submitted) == 1
    async with factory() as session:
        runs = (await session.execute(select(EvaluationRun))).scalars().all()
        assert len(runs) == 1 and runs[0].summary["execution"]["user_concurrency"] == 5
