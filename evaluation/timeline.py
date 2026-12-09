"""Pure scheduling logic for time-aware memory evaluations."""

from __future__ import annotations

from .datasets.base import Query, WriteEvent


def build_timeline(
    events: list[WriteEvent], queries: list[Query]
) -> list[tuple[list[WriteEvent], Query, list[WriteEvent]]]:
    """Return pending writes, query, and all writes visible at that query.

    A missing ``as_of`` preserves the legacy end-of-history query behavior.
    Every write must be visible to at least one query, otherwise a run would
    charge for data that cannot affect any reported answer.
    """
    ordered_events = sorted(events, key=lambda event: event.timestamp)
    ordered_queries = sorted(
        enumerate(queries),
        key=lambda pair: (
            pair[1].as_of is None,
            pair[1].as_of.timestamp() if pair[1].as_of is not None else 0,
            pair[0],
        ),
    )
    steps: list[tuple[list[WriteEvent], Query, list[WriteEvent]]] = []
    next_event = 0
    for _, query in ordered_queries:
        start = next_event
        while next_event < len(ordered_events) and (
            query.as_of is None or ordered_events[next_event].timestamp <= query.as_of
        ):
            next_event += 1
        steps.append((ordered_events[start:next_event], query, ordered_events[:next_event]))
    if next_event != len(ordered_events):
        raise ValueError("评测数据集包含最后一个查询之后的写入事件")
    return steps
