"""Replay actual previous model outputs, including the rejected quote contract."""
import json
from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest

from mnemos.core.ingestion.extractor import MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.references import SemanticDecision, provenance
from mnemos.core.retrieval.intent import IntentClassifier, MemoryNeed
from mnemos.storage.models import RawEvent, StructuredMemory
from tests.semantic_fixtures import response

FIXTURE = json.loads((Path(__file__).parents[1]/"fixtures/recorded_semantic_decisions.json").read_text(encoding="utf-8"))
TIME_FIELDS = {"valid_from", "valid_to", "fact_valid_from", "fact_valid_to", "event_time_from", "event_time_to"}


def recorded_inputs(record):
    scope = record["scope"]
    source = RawEvent(event_id=UUID(record["source_event_uuid"]), event_type="message",
                      content=record["source_content"],
                      created_at=datetime.fromisoformat(record["source_message_time"]), **scope)
    context = []
    for item in record["context_memories"]:
        data = dict(item)
        for field in TIME_FIELDS:
            if data.get(field):
                data[field] = datetime.fromisoformat(data[field])
        data["source_event_ids"] = [UUID(value) for value in data["source_event_ids"]]
        data["memory_id"] = UUID(data["memory_id"])
        context.append(StructuredMemory(**data))
    originals = [RawEvent(event_id=UUID(item["event_id"]), event_type="message",
                          content=item["content"], created_at=datetime.fromisoformat(item["message_time"]),
                          **scope) for item in record["original_source_context"]]
    return source, context, originals


@pytest.mark.parametrize("record", FIXTURE["extractions"], ids=lambda record:record["source_event_uuid"])
def test_actual_recorded_reviews_preserve_all_used_originals_and_keep_rejecting_fake_quotes(record):
    source, context, originals = recorded_inputs(record)
    extractor = MemoryExtractor.__new__(MemoryExtractor)
    drafts,_ = extractor._parse_memories(json.loads(record["draft_response"]))
    if not record["contract_valid_in_original_run"]:
        with pytest.raises(ValueError):
            extractor._finish_semantic_review(record["review_response"], source, drafts, context, originals, True)
        return
    # Replay the archived schema/provenance contract unchanged. The current
    # finish gate additionally requires the new state ledger, tested separately.
    items,_,_ = extractor._validate_semantic_review(record["review_response"], source, drafts, context, originals, True)
    for item in items:
        reviewed = SemanticDecision.model_validate(provenance(item)["decision"])
        expected = {source.event_id, *(quote.event_id for quote in reviewed.evidence)}
        assert set(MemoryPersistenceService._source_ids(item, source.event_id, {})) == expected


@pytest.mark.parametrize("record", FIXTURE["intent_responses"], ids=lambda record:record["query"])
def test_actual_fact_target_is_not_skipped_by_its_inconsistent_none_field(record):
    result = IntentClassifier._parse_detailed(response(json.loads(record["response"])))
    if result.answer_target and result.lookup_clues:
        assert result.memory_need != MemoryNeed.NONE


@pytest.mark.parametrize("record", [r for r in FIXTURE["extractions"]
                                     if r["contract_valid_in_original_run"] and r["context_memories"]])
def test_archived_review_without_old_state_ledger_is_rejected_by_current_finish_gate(record):
    source, context, originals = recorded_inputs(record)
    extractor = MemoryExtractor.__new__(MemoryExtractor)
    drafts, _ = extractor._parse_memories(json.loads(record["draft_response"]))
    extractor._validate_semantic_review(record["review_response"], source, drafts, context, originals, True)
    with pytest.raises(ValueError) as error:
        extractor._finish_semantic_review(record["review_response"], source, drafts, context, originals, True)
    assert any(item["path"] == "state_review" for item in error.value.diagnostics)
