"""Development dataset timing and manual review export contracts."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from evaluation.datasets.loader import DatasetLoader
from evaluation.datasets.base import WriteEvent
from evaluation.runner import EvaluationRunner
from evaluation.timeline import build_timeline
from mnemos.api.routes import evaluation as routes
from scripts.prepare_memory_eval_review import prepare

PILOT = Path(__file__).resolve().parents[2] / "evaluation" / "datasets" / "mnemos-pilot-v0.1.json"


@pytest.mark.parametrize("collection,value", [("write_events", None), ("queries", []), ("queries", "text")])
def test_invalid_dataset_rows_raise_validation_errors(collection, value):
    data = json.loads(PILOT.read_text(encoding="utf-8"))
    data[collection][0] = value
    with pytest.raises(ValueError): DatasetLoader._validate_raw_data(data)


@pytest.mark.parametrize("field,value", [("query_id", []), ("query_id", ""), ("tenant_id", None),
    ("user_id", " " ), ("user_id", "x" * 129), ("query_text", 1), ("metadata", [])])
def test_invalid_scope_and_question_fields_are_rejected(field, value):
    data = json.loads(PILOT.read_text(encoding="utf-8")); data["queries"][0][field] = value
    with pytest.raises(ValueError): DatasetLoader._validate_raw_data(data)


@pytest.mark.parametrize("field", ["gold_source_event_ids", "optional_context_source_event_ids"])
@pytest.mark.parametrize("fault", ["unknown", "foreign", "future", "duplicate"])
def test_expected_source_must_be_visible_in_same_scope(field, fault):
    data = json.loads(PILOT.read_text(encoding="utf-8")); q = data["queries"][0]
    own = next(e for e in data["write_events"] if (e['tenant_id'], e['user_id']) == (q['tenant_id'], q['user_id']))
    if fault == "unknown": ids = ["nonexistent"]
    elif fault == "foreign":
        own["user_id"] = "different-user"; ids = [own["event_id"]]
    elif fault == "future": own["timestamp"] = "2099-01-01T00:00:00+00:00"; ids = [own["event_id"]]
    else: ids = [own["event_id"], own["event_id"]]
    q.setdefault("metadata", {})[field] = ids
    with pytest.raises(ValueError): DatasetLoader._validate_raw_data(data)


@pytest.mark.parametrize("name", ["../outside", "..\\outside", "/tmp/outside", "D:\\outside", "bad\0name", ""])
def test_evaluation_only_accepts_dataset_filenames(name):
    with pytest.raises(ValueError): routes._load_dataset(name)


def test_evaluation_rejects_symlink_outside_dataset_directory(tmp_path, monkeypatch):
    folder = tmp_path / "datasets"; folder.mkdir()
    other = tmp_path / "outside.json"; other.write_text("{}")
    (folder / "alias.json").symlink_to(other)
    monkeypatch.setattr(routes, "DATASETS_DIR", folder)
    with pytest.raises(ValueError, match="超出"): routes._load_dataset("alias")


def test_namespace_truncation_cannot_merge_two_tenants():
    from dataclasses import replace
    dataset = DatasetLoader.load_from_json(PILOT)
    a, b = "x" * 127 + "a", "x" * 127 + "b"
    dataset = replace(dataset, write_events=[replace(dataset.write_events[0], tenant_id=a),
                                            replace(dataset.write_events[0], tenant_id=b)], queries=[])
    with pytest.raises(ValueError, match="冲突"): DatasetLoader.namespace_for_run(dataset, str(uuid4()))


@pytest.mark.asyncio
async def test_evaluation_write_preserves_dataset_time_on_l0_event() -> None:
    timestamp = datetime(2026, 4, 1, tzinfo=UTC)
    event = WriteEvent(
        event_id="dated-event", tenant_id="tenant", user_id="user",
        session_id="session", event_type="message",
        content={"role": "user", "text": "An earlier message"},
        metadata=None, timestamp=timestamp,
    )
    raw_event = SimpleNamespace(event_id=uuid4(), created_at=datetime.now(UTC))
    session = SimpleNamespace(flush=AsyncMock(), commit=AsyncMock())
    ingestion = SimpleNamespace(
        write_raw_event_async=AsyncMock(return_value=(raw_event, False)),
        session=session,
    )
    runner = EvaluationRunner(ingestion, SimpleNamespace(), sync_extract=False)

    await runner._run_write_phase([event], wait_after_write=0, verbose=False)

    assert raw_event.created_at == timestamp
    session.flush.assert_awaited_once()
    assert runner.source_event_ids[str(raw_event.event_id)] == event.event_id


def test_pilot_dataset_loads_as_development_only() -> None:
    dataset = DatasetLoader.load_from_json(PILOT)
    assert len(dataset.queries) == 20
    assert {query.scenario.value for query in dataset.queries} == {
        "simple_recall", "multi_hop", "temporal", "conflict", "update", "abstention",
    }
    assert dataset.metadata["formal"] is False
    assert dataset.metadata["frozen"] is False


def test_temporal_query_only_sees_events_at_or_before_as_of() -> None:
    dataset = DatasetLoader.load_from_json(PILOT)
    query = next(item for item in dataset.queries if item.scenario.value == "temporal")
    steps = build_timeline(dataset.write_events, dataset.queries)
    visible = next(events for _, item, events in steps if item.query_id == query.query_id)
    scoped = [event for event in visible if event.user_id == query.user_id]
    assert scoped
    assert all(event.timestamp <= query.as_of for event in scoped)
    assert {event.event_id for event in scoped} >= set(query.metadata["gold_source_event_ids"])


def test_rejects_unzoned_question_time() -> None:
    raw = json.loads(PILOT.read_text(encoding="utf-8"))
    raw["queries"][0]["as_of"] = "2026-01-01T12:00:00"
    with pytest.raises(ValueError, match="必须包含时区"):
        DatasetLoader._validate_raw_data(raw)


def test_review_export_includes_visible_evidence_and_blank_judgments(tmp_path: Path) -> None:
    dataset = DatasetLoader.load_from_json(PILOT)
    query = next(item for item in dataset.queries if item.scenario.value == "temporal")
    result = tmp_path / "run.json"
    output = tmp_path / "review.csv"
    result.write_text(json.dumps({"result": {"query_results": [{
        "query_id": query.query_id,
        "query_text": query.query_text,
        "gold_metadata": query.metadata,
        "recalled_source_event_ids": [query.metadata["gold_source_event_ids"]],
    }]}}, ensure_ascii=False), encoding="utf-8")

    assert prepare(result, output, PILOT) == 1
    with output.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    visible = json.loads(row["visible_source_events"])
    assert set(query.metadata["gold_source_event_ids"]).issubset(
        {event["event_id"] for event in visible}
    )
    assert json.loads(row["recalled_source_event_ids"]) == [
        query.metadata["gold_source_event_ids"]
    ]
    assert row["answer_correct_0_or_1"] == ""
