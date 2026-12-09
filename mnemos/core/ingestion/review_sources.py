"""Request-local evidence choices; identities and exact text stay in code."""

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC
from typing import Any
from uuid import UUID

from mnemos.core.references import MAX_SOURCE_CHARS, source_content_text


class EvidenceIntegrityError(ValueError):
    """Reject generated identities or a corrupt catalogue without model repair."""


@dataclass(frozen=True)
class SourceBinding:
    event_id: UUID
    memory_id: int | None
    original_index: int
    quote_source: str


@dataclass(frozen=True)
class ReviewSources:
    bindings: tuple[SourceBinding, ...]
    originals: tuple[dict[str, Any], ...]
    memory_ids: tuple[int, ...]

    def choices(self) -> list[dict[str, Any]]:
        return [{"source_index": i, "memory_id": item.memory_id,
                 "original_index": item.original_index}
                for i, item in enumerate(self.bindings)]

    def indices(self, memory_id: int | None) -> list[int]:
        return [i for i, item in enumerate(self.bindings) if item.memory_id == memory_id]


def _fragments(text: str) -> list[str]:
    # An unresolved statement must fit the existing 1000-character memory cap.
    # Supply bounded continuous fragments, without interpreting names or facts.
    return [text[i:i + 1000] for i in range(0, len(text), 1000) if text[i:i + 1000].strip()]


def build_review_sources(event: Any, context: Sequence[Any], sources: Sequence[Any]) -> ReviewSources:
    """Freeze only visible, source-bound choices for this one review request."""
    originals, by_event, bindings = [], {}, []
    for raw in [event, *sources]:
        if any(getattr(raw, field) != getattr(event, field)
               for field in ("tenant_id", "user_id", "agent_id")):
            raise EvidenceIntegrityError("Evidence catalogue crosses the user scope")
        if raw.created_at is None or event.created_at is None:
            raise EvidenceIntegrityError("Evidence catalogue requires original message times")
        raw_time = raw.created_at.replace(tzinfo=UTC) if raw.created_at.tzinfo is None else raw.created_at
        event_time = event.created_at.replace(tzinfo=UTC) if event.created_at.tzinfo is None else event.created_at
        if raw_time > event_time:
            raise EvidenceIntegrityError("Evidence catalogue contains a future source")
        text = source_content_text(raw.content)
        if raw.event_id != event.event_id:
            text = text[:MAX_SOURCE_CHARS]
        identifier = str(raw.event_id)
        if identifier in by_event:
            previous = by_event[identifier]
            if previous["text"] != text or previous["message_time"] != str(raw.created_at):
                raise EvidenceIntegrityError("Conflicting originals share an event ID")
            continue
        by_event[identifier] = {"text": text, "message_time": str(raw.created_at), "indices": []}
        for fragment in _fragments(text):
            original_index = len(originals)
            originals.append({"original_index": original_index, "event_id": identifier,
                              "text": fragment, "message_time": str(raw.created_at),
                              "is_excerpt": len(source_content_text(raw.content)) > MAX_SOURCE_CHARS
                              if raw.event_id != event.event_id else False})
            by_event[identifier]["indices"].append(original_index)

    def bind(raw_id: str, memory_id: int | None) -> None:
        for index in by_event.get(raw_id, {}).get("indices", []):
            bindings.append(SourceBinding(UUID(raw_id), memory_id, index, originals[index]["text"]))

    bind(str(event.event_id), None)
    seen = set()
    for old in context:
        if type(old.id) is not int or old.id <= 0 or old.id in seen:
            raise EvidenceIntegrityError("Evidence catalogue requires unique integer memory IDs")
        seen.add(old.id)
        if any(getattr(old, field) != getattr(event, field)
               for field in ("tenant_id", "user_id", "agent_id")):
            raise EvidenceIntegrityError("Evidence catalogue memory crosses the user scope")
        for identifier in dict.fromkeys(str(value) for value in (old.source_event_ids or [])):
            bind(identifier, old.id)
    return ReviewSources(tuple(bindings), tuple(originals), tuple(old.id for old in context))


def hydrate_review(data: Any, catalogue: ReviewSources) -> dict[str, Any]:
    """Copy selected exact fields, never guess a source or normalize a wrong ID."""
    if not isinstance(data, dict):
        raise ValueError("Review must be an object")
    hydrated = copy.deepcopy(data)
    errors = []

    def hydrate(rows: Any, path: str, *, semantic: bool, memory_id: int | None = None) -> None:
        if not isinstance(rows, list):
            errors.append({"path": path, "type": "ValueError", "category": "selection",
                           "message": "Return a list of source_index selections"})
            return
        seen = set()
        for i, row in enumerate(rows):
            position = f"{path}[{i}]"
            if isinstance(row, dict) and any(key in row for key in ("event_id", "quote", "memory_id", "hash", "digest", "payload_digest")):
                error = EvidenceIntegrityError("Model evidence must contain choices, not generated identities or text")
                error.diagnostics = [{"path": position, "type": "EvidenceIntegrityError",
                                      "category": "integrity", "message": str(error)}]
                raise error
            index = row.get("source_index") if isinstance(row, dict) else None
            role = row.get("role") if isinstance(row, dict) else None
            allowed_keys = {"source_index", "role"} if semantic else {"source_index"}
            valid = (isinstance(row, dict) and set(row) == allowed_keys and type(index) is int
                     and 0 <= index < len(catalogue.bindings)
                     and (not semantic or isinstance(role, str) and role in {"fact", "identity", "replacement", "time"}))
            binding = catalogue.bindings[index] if valid else None
            if binding is not None and not semantic and binding.memory_id != memory_id:
                valid = False
            key = (index, role) if valid else None
            if not valid or key in seen:
                allowed = list(range(len(catalogue.bindings))) if semantic else catalogue.indices(memory_id)
                errors.append({"path": position, "type": "ValueError", "category": "selection",
                               "message": "Choose a distinct allowed integer source_index with the required role",
                               "actual": row, "allowed_source_indices": allowed})
                continue
            seen.add(key)
            rows[i] = {"event_id": str(binding.event_id), "quote": binding.quote_source}
            if semantic:
                rows[i].update(memory_id=binding.memory_id, role=role)

    for i, memory in enumerate(hydrated.get("memories", []) if isinstance(hydrated.get("memories"), list) else []):
        decision = memory.get("semantic_decision") if isinstance(memory, dict) else None
        if isinstance(decision, dict):
            hydrate(decision.get("evidence"), f"memories[{i}].semantic_decision.evidence", semantic=True)
    for i, state in enumerate(hydrated.get("state_review", []) if isinstance(hydrated.get("state_review"), list) else []):
        if isinstance(state, dict):
            if type(state.get("memory_id")) is not int or state['memory_id'] not in catalogue.memory_ids:
                error = EvidenceIntegrityError("State review must select an actual integer memory ID")
                error.diagnostics = [{"path": f"state_review[{i}].memory_id", "type": "EvidenceIntegrityError",
                                      "category": "integrity", "message": str(error),
                                      "allowed_memory_ids": list(catalogue.memory_ids)}]
                raise error
            hydrate(state.get("evidence"), f"state_review[{i}].evidence", semantic=False,
                    memory_id=state.get("memory_id"))
    if errors:
        error = ValueError("Invalid evidence selections")
        error.diagnostics = errors
        raise error
    return hydrated
