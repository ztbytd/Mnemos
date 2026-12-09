"""Bounded original-source context shared by worker and evaluation extraction."""

from collections.abc import Sequence
from typing import Any

from mnemos.core.references import MAX_SOURCE_EVENTS
from mnemos.storage.repositories.raw_events import RawEventRepository


def source_ids(memories: Sequence[Any]) -> list[Any]:
    return list(
        dict.fromkeys(value for memory in memories for value in (memory.source_event_ids or []))
    )[:MAX_SOURCE_EVENTS]


def load_source_context(session: Any, memories: Sequence[Any]) -> list[Any]:
    return RawEventRepository(session).get_by_event_ids(source_ids(memories))


async def load_source_context_async(session: Any, memories: Sequence[Any]) -> list[Any]:
    return await RawEventRepository(session).get_by_event_ids_async(source_ids(memories))
