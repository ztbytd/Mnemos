"""Offline scheduling, task-local usage, drain-on-failure and baseline metering."""

import asyncio
import copy
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from evaluation.concurrent import _SerializedBaseline, split_by_user
from evaluation.datasets.base import EvaluationDataset, Query, ScenarioType, WriteEvent
from evaluation.runner import EvaluationRunner
from mnemos.utils.model_usage import record_extraction_output, record_model_usage
from tests.semantic_fixtures import NOW
from tests.unit.test_draft_recovery_checkpoint import query_result


def dataset(users=10):
    writes, queries = [], []
    for index in range(users):
        user = f"u{index}"
        for day in (0, 2, 1):  # Deliberately unsorted input.
            writes.append(WriteEvent(f"{user}-w{day}", "tenant", user, None, "message",
                                     {"role": "user", "text": f"{user} event {day}"}, None,
                                     NOW + timedelta(days=day)))
        for day in (0, 2):
            queries.append(Query(f"{user}-q{day}", "tenant", user, "What is recorded?", [],
                                 ScenarioType.UPDATE, None, as_of=NOW + timedelta(days=day)))
    return EvaluationDataset("generic-concurrency", "1", "synthetic scheduling fixture", writes, queries)


class Session:
    async def flush(self):
        await asyncio.sleep(0)

    async def commit(self):
        await asyncio.sleep(0)


def fixture(monkeypatch, mode="full"):
    stored, seen = defaultdict(list), []
    tracking = {"active": 0, "peak": 0, "sessions": [], "checkpoint_active": 0, "checkpoint_peak": 0}
    gate = asyncio.Event()
    if mode == "open_source":
        from unittest.mock import AsyncMock
        from evaluation.baselines import ExternalOpenSourceBaseline

        async def baseline_write(self, **kwargs):
            record_model_usage(kind="baseline", prompt_tokens=7, completion_tokens=3)
            await asyncio.sleep(0)
            stored[(kwargs["tenant_id"], kwargs["user_id"])].append(kwargs["content"]["text"])

        monkeypatch.setattr(ExternalOpenSourceBaseline, "__init__", lambda self: None)
        monkeypatch.setattr(ExternalOpenSourceBaseline, "check_identity", AsyncMock(return_value={"ready": True}))
        monkeypatch.setattr(ExternalOpenSourceBaseline, "write", baseline_write)
        monkeypatch.setattr(ExternalOpenSourceBaseline, "recall", AsyncMock(return_value=[]))

    class Ingest:
        def __init__(self):
            self.session = Session()

        async def write_raw_event_async(self, **kwargs):
            record_model_usage(kind="extraction", prompt_tokens=7, completion_tokens=3)
            await asyncio.sleep(0)
            stored[(kwargs["tenant_id"], kwargs["user_id"])].append(kwargs["content"]["text"])
            return SimpleNamespace(event_id=uuid4()), False

    async def recall(self, queries, *_):
        query = queries[0]
        if mode == "history_concat":
            visible = [item["text"] for item in self.event_history[(query.tenant_id, query.user_id)]]
        else:
            if mode == "open_source":
                await self.external_baseline.recall(tenant_id=query.tenant_id, user_id=query.user_id,
                                                    query=query.query_text, limit=10)
            visible = list(stored[(query.tenant_id, query.user_id)])
        day = (query.as_of - NOW).days
        expected = [f"{query.user_id} event {d}" for d in range(day + 1)]
        assert visible == expected  # No future events or another user's state.
        record_model_usage(kind="chat", prompt_tokens=11, completion_tokens=5)
        await asyncio.sleep(0)
        result = query_result(query)
        result.answer = " | ".join(visible)
        seen.append((query.query_id, tuple(visible)))
        self.recall_latencies.append(result.latency_ms)
        return [result]

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)

    @asynccontextmanager
    async def factory():
        ingest = Ingest()
        child = EvaluationRunner(ingest, SimpleNamespace(), mode=mode)
        tracking["sessions"].append(ingest.session)
        tracking["active"] += 1
        tracking["peak"] = max(tracking["peak"], tracking["active"])
        if tracking["active"] == 5:
            gate.set()
        try:
            await gate.wait()
            yield child
        finally:
            tracking["active"] -= 1

    return stored, seen, tracking, factory, Ingest


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["full", "history_concat", "vector_only", "open_source", "no_intent", "no_temporal"])
async def test_five_user_replays_match_serial_visibility_and_keep_monotone_checkpoints(monkeypatch, mode):
    stored, seen, tracking, factory, Ingest = fixture(monkeypatch, mode)
    data = dataset()
    checkpoints = []

    async def checkpoint(result):
        tracking["checkpoint_active"] += 1
        tracking["checkpoint_peak"] = max(tracking["checkpoint_peak"], tracking["checkpoint_active"])
        await asyncio.sleep(0)
        checkpoints.append(copy.deepcopy(result))
        tracking["checkpoint_active"] -= 1

    parent = EvaluationRunner(Ingest(), SimpleNamespace(), mode=mode)
    metrics = await parent.run_evaluation(data, 0, False, user_concurrency=5,
                                          runner_factory=factory, checkpoint=checkpoint)
    result = parent.partial_result
    assert tracking["peak"] == 5 and tracking["active"] == 0
    assert len({id(session) for session in tracking["sessions"]}) == 10
    assert tracking["checkpoint_peak"] == 1
    assert result["execution"]["user_concurrency"] == 5
    assert result["execution"]["effective_user_concurrency"] == 5
    assert result["execution"]["status"] == "completed"
    assert result["execution"]["baseline_operation_concurrency"] == (1 if mode == "open_source" else None)
    assert all(row["status"] == "completed" for row in result["execution"]["user_progress"])
    assert result["execution"]["committed_writes"] == (0 if mode == "history_concat" else 30)
    assert [row["query_id"] for row in result["query_results"]] == [q.query_id for q in data.queries]
    assert metrics.cost.total_llm_calls == (20 if mode == "history_concat" else 50)
    assert metrics.cost.total_input_tokens == (220 if mode == "history_concat" else 430)
    for field in ("committed_writes", "processed_queries"):
        counts = [snapshot["execution"][field] for snapshot in checkpoints]
        assert counts == sorted(counts)
    assert checkpoints[-1]["execution"]["processed_queries"] == 20

    concurrent_answers = {row["query_id"]: row["answer"] for row in result["query_results"]}
    stored.clear()
    serial = EvaluationRunner(Ingest(), SimpleNamespace(), mode=mode)
    await serial.run_evaluation(data, 0, False)
    assert {row["query_id"]: row["answer"] for row in serial.partial_result["query_results"]} == concurrent_answers
    assert serial.partial_result["cost"] == result["cost"]


@pytest.mark.asyncio
async def test_failure_drains_in_flight_responses_keeps_all_diagnostics_and_stops_queued_users(monkeypatch):
    started, peer_started = [], asyncio.Event()
    finish_peers = asyncio.Event()
    children, checkpoints = [], []

    async def recall(self, queries, *_):
        query = queries[0]
        started.append(query.user_id)
        if len(started) == 5:
            peer_started.set()
        await peer_started.wait()
        if query.user_id in {"u0", "u1"}:
            self._current_source_event_id = f"source-{query.user_id}"
            record_model_usage(kind="extraction_review", prompt_tokens=13, completion_tokens=2)
            record_extraction_output(kind="extraction_review", source_event_id=self._current_source_event_id,
                                     output=f"original-response-{query.user_id}",
                                     validation_errors=[{"type": "ValueError", "message": "synthetic failure"}])
            raise ValueError(f"synthetic failure {query.user_id}")
        await finish_peers.wait()
        record_model_usage(kind="chat", prompt_tokens=17, completion_tokens=4)
        return [query_result(query)]

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)

    @asynccontextmanager
    async def factory():
        child = EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")
        children.append(child)
        yield child

    async def checkpoint(result):
        checkpoints.append(copy.deepcopy(result))
        if result["execution"].get("failures"):
            finish_peers.set()

    parent = EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")
    with pytest.raises(ValueError, match="synthetic failure"):
        await asyncio.wait_for(parent.run_evaluation(dataset(), 0, False, user_concurrency=5,
                                                     runner_factory=factory, checkpoint=checkpoint), 5)
    result = parent.partial_result
    assert len(children) == 5 and set(started) == {f"u{i}" for i in range(5)}
    assert result["execution"]["status"] == "failed"
    assert result["execution"]["processed_queries"] == 3
    assert result["cost"]["total_llm_calls"] == 5
    assert result["cost"]["total_input_tokens"] == 77
    assert len(result["execution"]["failures"]) == 2
    assert {failure["extraction_outputs"][0]["output"] for failure in result["execution"]["failures"]} == {
        "original-response-u0", "original-response-u1"}
    assert sum(row["status"] == "not_started" for row in result["execution"]["user_progress"]) == 5
    assert sum(row["status"] == "stopped" for row in result["execution"]["user_progress"]) == 3
    assert checkpoints[-1]["execution"]["processed_queries"] == 3


def test_user_partition_keeps_tenants_separate_and_rejects_unqueried_writes():
    data = dataset(1)
    second = copy.deepcopy(data)
    for item in [*second.write_events, *second.queries]:
        item.tenant_id = "other-tenant"
        if hasattr(item, "query_id"):
            item.query_id += "-other"
        else:
            item.event_id += "-other"
    data.write_events.extend(second.write_events)
    data.queries.extend(second.queries)
    assert set(split_by_user(data)) == {("tenant", "u0"), ("other-tenant", "u0")}
    data.queries = [q for q in data.queries if q.tenant_id == "tenant"]
    with pytest.raises(ValueError, match="最后一个查询"):
        split_by_user(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, 6, True, 2.5])
async def test_invalid_concurrency_is_rejected_before_any_operation(value):
    runner = EvaluationRunner(SimpleNamespace(), SimpleNamespace())
    with pytest.raises(ValueError, match="并发数"):
        await runner.run_evaluation(dataset(), verbose=False, user_concurrency=value)


@pytest.mark.asyncio
async def test_mem0_operations_do_not_overlap_and_usage_is_attributed_to_its_caller(monkeypatch):
    from evaluation.baselines import ExternalOpenSourceBaseline
    from mnemos.utils.model_usage import collect_model_usage

    meter = {"calls": 0, "active": 0, "peak": 0, "identity": 0}
    monkeypatch.setattr(ExternalOpenSourceBaseline, "__init__", lambda self: None)

    async def identity(self):
        meter["identity"] += 1
        return {"ready": True}

    async def write(self, **kwargs):
        before = meter["calls"]
        meter["active"] += 1
        meter["peak"] = max(meter["peak"], meter["active"])
        await asyncio.sleep(0)
        meter["calls"] += 1
        await asyncio.sleep(0)
        record_model_usage(kind="baseline", calls=meter["calls"] - before, prompt_tokens=kwargs["tokens"])
        meter["active"] -= 1

    monkeypatch.setattr(ExternalOpenSourceBaseline, "check_identity", identity)
    monkeypatch.setattr(ExternalOpenSourceBaseline, "write", write)
    baseline = _SerializedBaseline(lambda: False)

    async def caller(tokens):
        with collect_model_usage() as usage:
            await baseline.check_identity()
            await baseline.write(tokens=tokens)
            return usage

    buckets = await asyncio.gather(*(caller(value) for value in range(1, 6)))
    assert meter["peak"] == 1 and meter["identity"] == 1
    assert [bucket.total_calls for bucket in buckets] == [1] * 5
    assert [bucket.prompt_tokens for bucket in buckets] == list(range(1, 6))


@pytest.mark.asyncio
async def test_coordinator_cancellation_drains_and_captures_current_sdk_responses(monkeypatch):
    started, ready, release = [], asyncio.Event(), asyncio.Event()

    async def recall(self, queries, *_):
        started.append(queries[0].user_id)
        if len(started) == 5:
            ready.set()
        await release.wait()
        record_model_usage(kind="chat", prompt_tokens=9, completion_tokens=2)
        return [query_result(queries[0])]

    monkeypatch.setattr(EvaluationRunner, "_run_recall_phase", recall)

    @asynccontextmanager
    async def factory():
        yield EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")

    parent = EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")
    task = asyncio.create_task(parent.run_evaluation(dataset(), 0, False, user_concurrency=5,
                                                    runner_factory=factory))
    await asyncio.wait_for(ready.wait(), 5)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(started) == 5
    assert parent.partial_result["execution"]["status"] == "failed"
    assert parent.partial_result["execution"]["failure"]["type"] == "CancelledError"
    assert parent.partial_result["execution"]["processed_queries"] == 5
    assert parent.partial_result["cost"]["total_llm_calls"] == 5
    assert parent.partial_result["cost"]["total_input_tokens"] == 45


@pytest.mark.parametrize("value", [0, 6, True, 2.5, "5"])
def test_api_rejects_invalid_concurrency(value):
    from pydantic import ValidationError
    from mnemos.api.routes.evaluation import EvalRunRequest

    with pytest.raises(ValidationError):
        EvalRunRequest(dataset="synthetic", user_concurrency=value)


def test_reduced_dispatch_uses_five_and_preserves_intent_before_submission(monkeypatch, tmp_path):
    from scripts import run_thesis_reduced as reduced

    saved, submitted = [], []

    def api(method, path, payload=None):
        if method == "GET":
            return []
        assert saved[-1]["runs"]["full"]["status"] == "submitting"
        submitted.append(payload)
        raise OSError("offline submission intercepted")

    monkeypatch.setattr(reduced.formal, "api", api)
    monkeypatch.setattr(reduced.formal, "save_manifest", lambda _, value: saved.append(copy.deepcopy(value)))
    with pytest.raises(OSError, match="intercepted"):
        reduced.run_mode(tmp_path, {"dataset": "synthetic", "runs": {}}, "full")
    assert submitted[0]["user_concurrency"] == 5


def test_original_three_round_dispatch_retains_serial_setting(monkeypatch, tmp_path):
    from scripts import run_thesis_formal as formal

    submitted = []

    def api(method, path, payload=None):
        submitted.append(payload)
        raise OSError("offline submission intercepted")

    monkeypatch.setattr(formal, "api", api)
    with pytest.raises(OSError, match="intercepted"):
        formal.run(tmp_path, {"runs": {}})
    assert submitted[0]["user_concurrency"] == 1


def test_frozen_dataset_partitions_preserve_all_original_events_and_queries():
    from pathlib import Path
    from evaluation.datasets.loader import DatasetLoader

    data = DatasetLoader.load_from_json(Path(__file__).resolve().parents[2] /
                                       "evaluation/datasets/mnemos-thesis-dialogues-v1.json")
    groups = split_by_user(data)
    assert len(groups) == 10
    assert sum(len(group.write_events) for group in groups.values()) == 120
    assert sum(len(group.queries) for group in groups.values()) == 60
    assert all(len(group.queries) == 6 for group in groups.values())
    assert {id(event) for group in groups.values() for event in group.write_events} == {id(e) for e in data.write_events}
    assert {id(query) for group in groups.values() for query in group.queries} == {id(q) for q in data.queries}
