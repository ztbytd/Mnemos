"""Actual rejected reviews and general repair feedback; no live model claims.

Successful corrections below are explicitly authored mock responses. They prove
the protocol/validator, not that a provider will produce a valid next response.
"""
import copy
import json
from pathlib import Path

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory, MemoryExtractor
from mnemos.utils.model_usage import collect_model_usage
from tests.semantic_fixtures import authored_state_review, decision, event, extractor, indexed_review, response, reviewed_payload
from tests.unit.test_recorded_semantic_contracts import recorded_inputs

RECORDS = json.loads((Path(__file__).parents[1] / "fixtures/recorded_review_feedback_failures.json")
                     .read_text(encoding="utf-8"))["extractions"]


@pytest.mark.parametrize("record", RECORDS, ids=lambda item: item["user_id"])
@pytest.mark.parametrize("review_index", [0, 1])
def test_actual_invalid_reviews_remain_rejected_with_complete_item_diagnostics(record, review_index):
    source, context, originals = recorded_inputs(record)
    service = MemoryExtractor.__new__(MemoryExtractor)
    drafts, _, _ = service._prepare_draft(record["draft_response"])
    with collect_model_usage(capture_outputs=True) as usage:
        with pytest.raises(ValueError) as error:
            service._finish_semantic_review(record["review_responses"][review_index],
                                             source, drafts, context, originals, True)
    diagnostics = error.value.diagnostics
    if record["user_id"] == "thesis-u06":
        assert [item["path"] for item in diagnostics] == ["memories[0]", "memories[1]"]
        assert all(item["declared_context_memory_ids"] == [6810] for item in diagnostics)
        assert all(item["quoted_identity_memory_ids"] == [] for item in diagnostics)
    elif review_index == 0:
        assert diagnostics[0]["path"] == "memories[0]"
        assert diagnostics[0]["identity"] == "context"
        assert diagnostics[0]["declared_context_memory_ids"] == []
    else:
        assert diagnostics[0]["path"] == "draft_coverage"
        assert diagnostics[0]["expected_draft_indices"] == [0]
        assert diagnostics[0]["actual_count"] == 0
    assert usage.model_outputs[0]["validation_errors"] == diagnostics
    assert usage.model_outputs[0]["output"] == record["review_responses"][review_index]


def authored_correction(record, context, originals):
    """Explicit test output, never an actual provider correction or new truth."""
    good = json.loads(record["review_responses"][0])
    by_id = {old.id: old for old in context}
    by_event = {str(raw.event_id): raw for raw in originals}
    for item in good["memories"]:
        premise_ids = [6801, 6810] if record["user_id"] == "thesis-u06" else [6826]
        item["context_memory_ids"] = premise_ids
        for identifier in premise_ids:
            original = by_event[str(by_id[identifier].source_event_ids[0])]
            item["semantic_decision"]["evidence"].append({
                "event_id": str(original.event_id), "memory_id": identifier,
                "role": "identity", "quote": original.content["text"],
            })
    good['state_review'] = authored_state_review(good, context, originals)
    return good


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("record", RECORDS, ids=lambda item: item["user_id"])
@pytest.mark.parametrize("correction_valid", [False, True])
async def test_actual_failures_use_one_complete_correction_and_preserve_original_coverage(
    asynchronous, record, correction_valid,
):
    source, context, originals = recorded_inputs(record)
    draft, bad = json.loads(record["draft_response"]), json.loads(record["review_responses"][0])
    good = authored_correction(record, context, originals)
    service = extractor(draft, bad)
    create = service.async_client.chat.completions.create if asynchronous else service.client.chat.completions.create
    create.side_effect = [response(draft), response(bad), response(good if correction_valid else bad)]
    with collect_model_usage(capture_outputs=True) as usage:
        if correction_valid:
            result = await service.extract_async(source, context, source_events=originals) if asynchronous else \
                service.extract(source, context, source_events=originals)
            assert len(result.memories) == len(good["memories"])
            assert result.semantic_review_attempts == 2
        else:
            with pytest.raises(ValueError):
                if asynchronous:
                    await service.extract_async(source, context, source_events=originals)
                else:
                    service.extract(source, context, source_events=originals)
    assert create.call_count == usage.total_calls == 3
    repair_messages = create.call_args_list[2].kwargs["messages"]
    initial_payload = json.loads(repair_messages[1]["content"])
    feedback = json.loads(repair_messages[-1]["content"])
    assert feedback["review_contract"] == initial_payload["review_contract"]
    assert feedback["review_contract"]["required_draft_indices"] == [0]
    assert len(feedback["validation_errors"]) == len(bad["memories"])
    assert feedback["validation_errors"] == usage.model_outputs[1]["validation_errors"]
    assert "two evidence entries" in feedback["instruction"]
    assert "ORIGINAL draft indices" in feedback["instruction"]
    assert repair_messages[-2]["content"] == json.dumps(indexed_review(bad, initial_payload), ensure_ascii=False)
    assert bool(usage.model_outputs[2]["validation_errors"]) != correction_valid


def test_coverage_and_independent_memory_errors_are_reported_together_without_reindexing():
    source = event("A package arrived and an invoice was archived.")
    item = ExtractedMemory(memory_type="event", content=source.content["text"])
    bad = reviewed_payload([item, item, item], [decision(source)] * 3, 2)
    bad["draft_coverage"] = []
    bad["memories"][0]["content"] = ""
    bad["memories"][1]["semantic_decision"]["evidence"][0]["quote"] = "fabricated quote"
    bad["memories"][2]["semantic_decision"]["identity"] = "context"
    service = extractor({}, {})
    with pytest.raises(ValueError) as error:
        service._finish_semantic_review(json.dumps(bad), source, [item, item], [], [], True)
    diagnostics = error.value.diagnostics
    assert [item["path"] for item in diagnostics] == [
        "draft_coverage", "memories[0]", "memories[1]", "memories[2]",
    ]
    assert diagnostics[0]["expected_draft_indices"] == [0, 1]


def test_successful_parse_keeps_original_temporal_diagnostic_indices_after_item_scan():
    source = event("Two independent states.")
    item = ExtractedMemory(memory_type="fact", content=source.content["text"])
    good = reviewed_payload([item, item], [decision(source)] * 2, 1)
    good["memories"][1]["event_time_from"] = "invalid model date"
    service = extractor({}, {})
    _, diagnostics, _ = service._finish_semantic_review(json.dumps(good), source, [item], [], [], True)
    assert len(diagnostics) == 1 and diagnostics[0].memory_index == 1


@pytest.mark.parametrize("fault", ["out_of_scope", "fake_quote", "no_replacement", "no_time", "duplicate_target"])
def test_expanded_feedback_keeps_strict_rejections_for_other_contract_failures(fault):
    record = RECORDS[0]
    source, context, originals = recorded_inputs(record)
    good = authored_correction(record, context, originals)
    bad = copy.deepcopy(good)
    item = bad["memories"][0]
    if fault == "out_of_scope":
        item["context_memory_ids"].append(999999)
    elif fault == "fake_quote":
        item["semantic_decision"]["evidence"][0]["quote"] = "never stated"
    elif fault == "no_replacement":
        item["semantic_decision"]["replacement_supported"] = False
    elif fault == "no_time":
        item["semantic_decision"]["time_supported"] = False
    else:
        bad["memories"].append(copy.deepcopy(item))
    with pytest.raises(ValueError):
        extractor({}, {})._finish_semantic_review(json.dumps(bad), source, [item], context, originals, True)
