"""Generic malformed-draft recovery and interrupted-evaluation contracts."""

import copy
import json
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evaluation.datasets.base import EvaluationDataset, Query, ScenarioType, WriteEvent
from evaluation.runner import EvaluationRunner, QueryRunResult
from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.utils.model_usage import collect_model_usage, record_extraction_output, record_model_usage
from tests.semantic_fixtures import NOW, decision, event, extractor, indexed_review, response, reviewed_payload


def malformed_draft(fault, item):
    raw = item.model_dump(mode="json")
    if fault in {"equal_event", "reversed_event", "equal_fact", "reversed_fact"}:
        prefix = "event_time" if fault.endswith("event") else "fact_valid"
        raw[prefix + "_from"] = NOW.isoformat()
        raw[prefix + "_to"] = (NOW if fault.startswith("equal") else NOW - timedelta(days=1)).isoformat()
    elif fault == "target":
        raw.update(operation="replace", target_memory_id=None)
    elif fault == "content":
        raw["content"] = ""
    elif fault == "member":
        raw = "invalid memory object"
    elif fault == "missing_type":
        raw.pop("memory_type")
    if fault == "envelope":
        return {"memories": "not a list"}, 0
    if fault == "root":
        return [raw], 0
    return {"memories": [raw]}, 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fault", ["equal_event", "reversed_event", "equal_fact", "reversed_fact",
                                 "target", "content", "member", "missing_type", "envelope", "root",
                                 "empty_response", "invalid_json"])
async def test_first_draft_fault_is_reviewed_without_rerunning_draft(asynchronous, fault):
    source = event("The parcel was delivered.")
    item = ExtractedMemory(memory_type="event", content="The parcel was delivered.")
    draft, count = malformed_draft(fault, item)
    good = reviewed_payload([item], [decision(source)], count)
    service = extractor(draft, good)
    first = response(draft)
    if fault in {"empty_response", "invalid_json"}:
        first.choices[0].message.content = None if fault == "empty_response" else '{"memories":['
        count = 0
        good = reviewed_payload([item], [decision(source)], 0)
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    create.side_effect = [first, response(good)]
    with collect_model_usage(capture_outputs=True) as usage:
        result = await service.extract_async(source) if asynchronous else service.extract(source)
    assert result.memories[0].content == item.content
    assert result.memories[0].event_time_from is None and result.memories[0].event_time_to is None
    assert result.tokens_used == 30 and result.semantic_review_attempts == 1
    assert create.call_count == usage.total_calls == 2
    payload = json.loads(create.call_args_list[1].kwargs["messages"][1]["content"])
    assert payload["source_text"] == source.content["text"]
    assert payload["draft_validation_errors"]
    assert payload["draft_response"] == first.choices[0].message.content
    assert len(payload["draft_memories"]) == count
    assert usage.model_outputs[0]["validation_errors"]
    assert usage.model_outputs[0]["output"] == first.choices[0].message.content
    assert usage.model_outputs[-1]["validation_errors"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("review_fault", ["interval", "quote", "coverage", "root",
                                        "disposition_list", "disposition_object"])
@pytest.mark.parametrize("repair_succeeds", [False, True])
async def test_final_write_contract_is_preserved_and_review_repair_is_bounded(
    asynchronous, review_fault, repair_succeeds,
):
    source = event("The device has been shipped.")
    item = ExtractedMemory(memory_type="event", content=source.content["text"])
    draft, _ = malformed_draft("equal_event", item)
    good = reviewed_payload([item], [decision(source)])
    bad = copy.deepcopy(good)
    if review_fault == "interval":
        bad["memories"][0].update(event_time_from=NOW.isoformat(), event_time_to=NOW.isoformat())
    elif review_fault == "quote":
        bad["memories"][0]["semantic_decision"]["evidence"][0]["quote"] = "Invented original quote."
    elif review_fault == "coverage":
        bad["draft_coverage"] = []
    elif review_fault.startswith("disposition_"):
        bad["draft_coverage"][0]["disposition"] = [] if review_fault == "disposition_list" else {}
    else:
        bad = []
    service = extractor(draft, bad)
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    create.side_effect = [response(draft), response(bad), response(good if repair_succeeds else bad)]
    with collect_model_usage(capture_outputs=True) as usage:
        if repair_succeeds:
            result = await service.extract_async(source) if asynchronous else service.extract(source)
            assert result.semantic_review_attempts == 2 and result.tokens_used == 45
        else:
            with pytest.raises(ValueError):
                if asynchronous:
                    await service.extract_async(source)
                else:
                    service.extract(source)
    assert create.call_count == usage.total_calls == 3
    assert len(usage.model_outputs) == 3
    request = json.loads(create.call_args_list[1].kwargs["messages"][1]["content"])
    assert usage.model_outputs[1]["output"] == json.dumps(indexed_review(bad, request), ensure_ascii=False)
    assert usage.model_outputs[1]["validation_errors"]
    if review_fault.startswith("disposition_"):
        assert usage.model_outputs[1]["validation_errors"][0]["type"] == "ValueError"
    assert bool(usage.model_outputs[-1]["validation_errors"]) != repair_succeeds


def tiny_dataset():
    writes = [WriteEvent(f"w{i}", "tenant", "user", None, "message",
                         {"role": "user", "text": f"Independent fact {i}."}, None, NOW + timedelta(days=i))
              for i in range(2)]
    queries = [Query(f"q{i}", "tenant", "user", "What is recorded?", [], ScenarioType.SIMPLE_RECALL,
                     None, as_of=NOW + timedelta(days=i)) for i in range(2)]
    return EvaluationDataset("synthetic", "1", "checkpoint test", writes, queries)


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_succeeds", [False, True])
async def test_failed_extraction_counts_raw_write_only_after_commit(monkeypatch, commit_succeeds):
    source = event("The parcel was delivered.")
    dataset = tiny_dataset()

    @asynccontextmanager
    async def savepoint():
        yield

    session = SimpleNamespace(flush=AsyncMock(), commit=AsyncMock(), begin_nested=savepoint)
    if not commit_succeeds:
        session.commit.side_effect = OSError("Synthetic commit failure")
    queue = SimpleNamespace(get_by_event_id_async=AsyncMock(return_value=SimpleNamespace(id=1)),
                            mark_processing_async=AsyncMock(), mark_failed_async=AsyncMock())
    ingestion = SimpleNamespace(session=session, extraction_queue_repo=queue,
                                write_raw_event_async=AsyncMock(return_value=(source, True)))
    runner = EvaluationRunner(ingestion, SimpleNamespace())
    monkeypatch.setattr("evaluation.runner.StructuredMemoryRepository", lambda _: SimpleNamespace(
        get_valid_memories_async=AsyncMock(return_value=[])))
    monkeypatch.setattr("evaluation.runner.load_source_context_async", AsyncMock(return_value=[]))
    monkeypatch.setattr("evaluation.runner.MemoryExtractor", lambda: SimpleNamespace(
        extract_async=AsyncMock(side_effect=ValueError("Final review invalid"))))
    with pytest.raises(ValueError if commit_succeeds else OSError):
        await runner._run_write_phase(dataset.write_events[:1], 0, False)
    assert session.commit.call_count == 1
    assert runner._committed_writes == int(commit_succeeds)
    assert runner.write_latencies == []


def query_result(query):
    return QueryRunResult(query, ["Independent fact"], [["w0"]], ["current"], "task",
                          "A supported answer [M1].", 10, True, True, 1, 0, None,
                          retrieval_trace={"answer_target": "recorded relation"},
                          answer_citations=[{"memory_id": 1}],
                          delivered_l0_sources={"source": ["Original source."]},
                          answer_system_prompt="Prompt with actual supplied evidence")


@pytest.mark.asyncio
async def test_failure_keeps_completed_answer_and_usage_from_failed_stage(monkeypatch):
    runner = EvaluationRunner(SimpleNamespace(), SimpleNamespace())
    dataset = tiny_dataset()
    saved = []

    async def checkpoint(result):
        saved.append(copy.deepcopy(result))

    async def write(events, *_):
        current = events[0]
        runner._current_stage = "extraction"
        runner._current_event_id = current.event_id
        runner._current_source_event_id = current.event_id
        record_model_usage(kind="extraction", prompt_tokens=11, completion_tokens=7)
        record_extraction_output(kind="extraction", source_event_id=current.event_id,
                                 output='{"malformed": "draft"}',
                                 validation_errors=[{"message": "interval failure"}])
        if current.event_id == "w1":
            raise ValueError("Final review still invalid")
        runner._committed_writes += 1
        await runner._checkpoint()

    async def recall(queries, *_):
        record_model_usage(kind="chat", prompt_tokens=20, completion_tokens=10)
        return [query_result(queries[0])]

    monkeypatch.setattr(runner, "_run_write_phase", write)
    monkeypatch.setattr(runner, "_run_recall_phase", recall)
    with pytest.raises(ValueError):
        await runner.run_evaluation(dataset, 0, False, checkpoint=checkpoint)
    result = runner.partial_result
    assert result["execution"]["status"] == "failed" and result["execution"]["partial"]
    assert result["execution"]["processed_queries"] == result["execution"]["remaining_queries"] == 1
    assert result["execution"]["committed_writes"] == 1
    assert result["execution"]["event_id"] == "w1"
    assert result["execution"]["current_stage"] == "extraction"
    assert result["execution"]["extraction_outputs"][0]["output"] == '{"malformed": "draft"}'
    assert len(result["execution"]["extraction_outputs"]) == 1
    assert result["cost"]["total_llm_calls"] == runner.model_usage.total_calls == 3
    assert result["cost"]["total_input_tokens"] == 42
    assert result["cost"]["total_output_tokens"] == 24
    assert result["query_results"][0]["answer"] == "A supported answer [M1]."
    assert result["query_results"][0]["delivered_l0_sources"] == {"source": ["Original source."]}
    assert result["query_results"][0]["answer_system_prompt"].startswith("Prompt")
    assert saved[-1]["query_results"][0] == result["query_results"][0]
    assert saved[-1]["cost"]["total_llm_calls"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_at", ["initialization", "query", None])
async def test_checkpoint_failure_cannot_report_completion(monkeypatch, failure_at):
    runner = EvaluationRunner(SimpleNamespace(), SimpleNamespace(), mode="history_concat")
    dataset = tiny_dataset()
    saved = []

    async def checkpoint(result):
        saved.append(copy.deepcopy(result))
        if failure_at == result["execution"]["current_stage"]:
            raise OSError("Synthetic checkpoint write failure")

    monkeypatch.setattr(runner, "_run_recall_phase", AsyncMock(side_effect=[
        [query_result(dataset.queries[0])], [query_result(dataset.queries[1])],
    ]))
    if failure_at:
        with pytest.raises(OSError):
            await runner.run_evaluation(dataset, 0, False, checkpoint=checkpoint)
        assert runner.partial_result["execution"]["status"] == "failed"
        assert runner.partial_result["execution"]["partial"]
        assert runner.partial_result["execution"]["current_stage"] == "checkpoint"
    else:
        metrics = await runner.run_evaluation(dataset, 0, False, checkpoint=checkpoint)
        assert not runner.partial_result["execution"]["partial"]
        assert runner.partial_result["execution"]["status"] == "completed"
        assert runner.partial_result["execution"]["remaining_queries"] == 0
        assert runner.partial_result["query_results"] == metrics.to_dict()["query_results"]
    assert len(saved[0]["query_results"]) == 0


def test_output_capture_is_opt_in_and_context_local():
    with collect_model_usage() as normal:
        record_extraction_output(kind="extraction", source_event_id="s", output="raw")
        with collect_model_usage(capture_outputs=True) as audit:
            record_extraction_output(kind="extraction", source_event_id="s", output="raw")
            assert audit.model_outputs[0]["output"] == "raw"
        assert normal.model_outputs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_invalid_member_does_not_drop_other_drafts_or_reindex_coverage(asynchronous):
    source = event("The parcel arrived. The invoice is archived.")
    first = ExtractedMemory(memory_type="event", content="The parcel arrived.")
    second = ExtractedMemory(memory_type="fact", content="The invoice is archived.")
    draft, _ = malformed_draft("equal_event", first)
    draft["memories"].append(second.model_dump(mode="json"))
    good = reviewed_payload([first, second], [decision(source), decision(source)], 2)
    service = extractor(draft, good)
    result = await service.extract_async(source) if asynchronous else service.extract(source)
    assert [memory.content for memory in result.memories] == [first.content, second.content]
    assert [note["draft_index"] for note in result.semantic_review_notes] == [0, 1]
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    payload = json.loads(create.call_args_list[1].kwargs["messages"][1]["content"])
    assert payload["draft_memories"] == draft["memories"]


@pytest.mark.asyncio
async def test_unapproved_temporal_claim_is_not_accepted_after_draft_recovery():
    source = event("The invoice is archived.")
    item = ExtractedMemory(memory_type="event", content=source.content["text"], event_time_from=NOW)
    draft, _ = malformed_draft("equal_event", item)
    bad = reviewed_payload([item], [decision(source).model_copy(update={"time_supported": False})])
    service = extractor(draft, bad)
    service.async_client.chat.completions.create.side_effect = [response(draft), response(bad), response(bad)]
    with pytest.raises(ValueError):
        await service.extract_async(source)
    assert service.async_client.chat.completions.create.call_count == 3
