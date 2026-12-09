"""Explicit synthetic model decisions for offline contract tests (no inference)."""

import copy
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import pytest

from mnemos.core.ingestion.extractor import MemoryExtractor
from mnemos.core.references import (
    EvidenceQuote,
    SemanticDecision,
    seal_decision,
    source_content_text,
)
from mnemos.storage.models import RawEvent, StructuredMemory

NOW = datetime(2026, 9, 29, 8, tzinfo=UTC)


def event(text, *, when=NOW, **kwargs):
    values = {
        "event_id": uuid4(),
        "tenant_id": "tenant",
        "user_id": "user",
        "agent_id": "agent",
        "event_type": "message",
        "content": {"role": "user", "text": text},
        "created_at": when,
    }
    values.update(kwargs)
    return RawEvent(**values)


def memory(identifier, content, source, **kwargs):
    values = {
        "id": identifier,
        "tenant_id": source.tenant_id,
        "user_id": source.user_id,
        "agent_id": source.agent_id,
        "memory_type": "fact",
        "content": content,
        "source_event_ids": [source.event_id],
        "confidence": 0.9,
        "valid_from": NOW - timedelta(days=1),
    }
    values.update(kwargs)
    return StructuredMemory(**values)


def decision(source, *, identity="direct", premises=(), target=None):
    quotes = [
        EvidenceQuote(
            event_id=source.event_id, role="fact", quote=source_content_text(source.content)
        )
    ]
    for old, original in premises:
        quotes.append(
            EvidenceQuote(
                event_id=original.event_id,
                memory_id=old.id,
                role="identity",
                quote=source_content_text(original.content)[:4000],
            )
        )
    if target:
        old, original = target
        quotes.append(
            EvidenceQuote(
                event_id=original.event_id,
                memory_id=old.id,
                role="replacement",
                quote=source_content_text(original.content),
            )
        )
    return SemanticDecision(
        identity=identity,
        evidence=quotes,
        time_supported=True,
        replacement_supported=bool(target),
        explanation="Synthetic reviewed decision",
    )


def authored_state_review(payload, context, originals):
    """Authored mock bindings only, not a semantic model decision or raw repair."""
    by_event = {str(raw.event_id): raw for raw in originals}
    rows = []
    for old in context:
        indices = [i for i, item in enumerate(payload['memories']) if item.get('target_memory_id') == old.id]
        operation = payload['memories'][indices[0]]['operation'] if indices else 'assert'
        source = next((by_event[str(identifier)] for identifier in old.source_event_ids if str(identifier) in by_event), None)
        rows.append({'memory_id':old.id,'disposition':{'replace':'replaced','retract':'retracted'}.get(operation,'retained'),
                     'result_indices':indices,'reason':'Explicit authored mock for the state contract',
                     'evidence':[{'event_id':str(source.event_id),'quote':source_content_text(source.content)[:4000]}] if source else []})
    return rows


def reviewed_payload(items, decisions, draft_count=1, *, context=(), originals=()):
    payload = {
        "memories": [
            {**item.model_dump(mode="json"), "semantic_decision": review.model_dump(mode="json")}
            for item, review in zip(items, decisions, strict=True)
        ],
        "original_checked": True,
        "draft_coverage": [
            {
                "draft_index": i,
                "result_indices": list(range(len(items))),
                "disposition": "corrected" if items else "not_memory",
                "reason": "Synthetic model reviewed the original",
            }
            for i in range(draft_count)
        ],
    }
    payload['state_review'] = authored_state_review(payload, context, originals)
    return payload


def response(payload):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def indexed_review(payload, request):
    """Convert authored legacy fixtures into explicit new wire selections.

    This is test data preparation, never production repair. Historical UUID/
    quote validator tests still exercise the stored schema directly. An invalid
    old fixture binding becomes an invalid selection, not an accepted source.
    """
    payload = copy.deepcopy(payload)
    if not isinstance(payload, dict):
        return payload
    originals = {item['original_index']: item for item in request['original_sources']}
    choices = request['allowed_sources']

    def encode(rows, semantic, memory_id=None):
        if not isinstance(rows, list):
            return rows
        result = []
        for row in rows:
            if not isinstance(row, dict) or 'source_index' in row:
                result.append(row)
                continue
            old_id = row.get('memory_id') if semantic else memory_id
            matching = [entry for entry in choices
                        if entry['memory_id'] == old_id
                        and originals[entry['original_index']]['event_id'] == row.get('event_id')
                        and isinstance(row.get('quote'), str)
                        and row['quote'] in originals[entry['original_index']]['text']]
            converted = {'source_index': matching[0]['source_index'] if matching else len(choices)}
            if semantic:
                converted['role'] = row.get('role')
            result.append(converted)
        return result

    for memory in payload.get('memories', []) if isinstance(payload.get('memories'), list) else []:
        if isinstance(memory, dict) and isinstance(memory.get('semantic_decision'), dict):
            evidence = memory['semantic_decision'].get('evidence')
            memory['semantic_decision']['evidence'] = encode(evidence, True)
    for row in payload.get('state_review', []) if isinstance(payload.get('state_review'), list) else []:
        if isinstance(row, dict):
            row['evidence'] = encode(row.get('evidence'), False, row.get('memory_id'))
    return payload


def _indexed_response(value, kwargs):
    messages = kwargs.get('messages', [])
    try:
        request = json.loads(messages[1]['content'])
        if request.get('review_contract', {}).get('evidence_protocol') != 'source_index_v1':
            return value
        payload = json.loads(value.choices[0].message.content)
    except (AttributeError, IndexError, TypeError, ValueError):
        return value
    value = copy.deepcopy(value)
    value.choices[0].message.content = json.dumps(indexed_review(payload, request), ensure_ascii=False)
    return value


class IndexedMock(Mock):
    def _execute_mock_call(self, *args, **kwargs):
        return _indexed_response(super()._execute_mock_call(*args, **kwargs), kwargs)


class IndexedAsyncMock(AsyncMock):
    async def _execute_mock_call(self, *args, **kwargs):
        return _indexed_response(await super()._execute_mock_call(*args, **kwargs), kwargs)


def extractor(draft, review):
    result = MemoryExtractor.__new__(MemoryExtractor)
    result.model = "offline-test"
    result.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=IndexedMock(side_effect=[response(draft), response(review)])
            )
        )
    )
    result.async_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=IndexedAsyncMock(side_effect=[response(draft), response(review)])
            )
        )
    )
    return result


def sealed(item, source, **kwargs):
    seal_decision(item, decision(source, **kwargs), source.event_id)
    return item


@pytest.fixture(autouse=True)
def reviewed_storage_inputs(monkeypatch):
    """Supply explicit reviewed synthetic inputs to older persistence unit tests.

    These tests exercise storage/embedding mechanics, not model quality. All real
    provenance validators still run; dedicated contract tests use no such fixture.
    """
    from mnemos.core.ingestion import persistence as module
    from mnemos.storage.repositories.raw_events import RawEventRepository

    sync, asynchronous = (
        module.MemoryPersistenceService.store,
        module.MemoryPersistenceService.store_async,
    )

    def prepare(service, items, kwargs):
        supplied_context = "current_memories" in kwargs
        context = list(kwargs.get("current_memories", []))
        if not supplied_context:
            for item in items:
                if item.target_memory_id is not None:
                    old = service.memory_repo.get_by_id(item.target_memory_id)
                    if isinstance(old, StructuredMemory):
                        context.append(old)
            kwargs["current_memories"] = context
        repository = module.RawEventRepository(service.session)
        originals = (
            []
            if isinstance(repository, RawEventRepository)
            else list(repository.get_by_event_ids([]))
        )
        generate_sources = isinstance(repository, RawEventRepository) or not originals
        scope = {
            key: kwargs.get(key, "default" if key == "agent_id" else None)
            for key in ("tenant_id", "user_id", "agent_id")
        }
        source = next((raw for raw in originals if raw.event_id == kwargs["source_event_id"]), None)
        if source is None:
            source = event(
                "\n".join(item.content for item in items),
                event_id=kwargs["source_event_id"],
                **scope,
            )
            if not originals:
                originals.append(source)
        by_id = {old.id: old for old in context}
        by_event = {raw.event_id: raw for raw in originals}
        old_sources = {}
        for old in context:
            if not old.source_event_ids:
                old.source_event_ids = [uuid4()]
            original = by_event.get(old.source_event_ids[0])
            if original is None:
                original = event(
                    old.content,
                    when=NOW - timedelta(days=1),
                    event_id=old.source_event_ids[0],
                    tenant_id=old.tenant_id,
                    user_id=old.user_id,
                    agent_id=old.agent_id,
                )
                if generate_sources:
                    originals.append(original)
                    by_event[original.event_id] = original
            elif (
                generate_sources
                and original.event_id != source.event_id
                and old.content not in original.content["text"]
            ):
                original.content = {
                    "role": "user",
                    "text": original.content["text"] + "\n" + old.content,
                }
            old_sources[old.id] = original
        for item in items:
            if item.structured_data and "_semantic_provenance" in item.structured_data:
                continue
            premises = [
                (by_id[value], old_sources[value])
                for value in item.context_memory_ids
                if value in by_id
            ]
            target = (
                (by_id[item.target_memory_id], old_sources[item.target_memory_id])
                if item.target_memory_id in by_id
                else None
            )
            sealed(
                item,
                source,
                identity="context" if premises else "direct",
                premises=premises,
                target=target,
            )
        fake = SimpleNamespace(
            get_by_event_ids=Mock(return_value=originals),
            get_by_event_ids_async=AsyncMock(return_value=originals),
        )
        return fake

    def store(service, items, **kwargs):
        repository = prepare(service, items, kwargs)
        with patch.object(module, "RawEventRepository", return_value=repository):
            return sync(service, items, **kwargs)

    async def store_async(service, items, **kwargs):
        repository = prepare(service, items, kwargs)
        with patch.object(module, "RawEventRepository", return_value=repository):
            return await asynchronous(service, items, **kwargs)

    monkeypatch.setattr(module.MemoryPersistenceService, "store", store)
    monkeypatch.setattr(module.MemoryPersistenceService, "store_async", store_async)
