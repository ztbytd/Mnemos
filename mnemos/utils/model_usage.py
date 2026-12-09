"""Request-local collection of actual model usage for reproducible evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class UsageBucket:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ModelUsage:
    by_kind: dict[str, UsageBucket] = field(default_factory=dict)
    capture_outputs: bool = False
    # Only the current extraction's responses are retained. Evaluation persists
    # these on failure; ordinary chat/worker requests do not capture raw outputs.
    model_outputs: list[dict] = field(default_factory=list)

    @property
    def total_calls(self) -> int:
        return sum(item.calls for item in self.by_kind.values())

    @property
    def prompt_tokens(self) -> int:
        return sum(item.prompt_tokens for item in self.by_kind.values())

    @property
    def completion_tokens(self) -> int:
        return sum(item.completion_tokens for item in self.by_kind.values())


_CURRENT_USAGE: ContextVar[ModelUsage | None] = ContextVar(
    "mnemos_model_usage", default=None
)


def _token_count(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


def record_model_usage(
    *,
    kind: str,
    calls: object = 1,
    prompt_tokens: object = 0,
    completion_tokens: object = 0,
) -> None:
    collector = _CURRENT_USAGE.get()
    if collector is None:
        return
    normalized_calls = _token_count(calls)
    if normalized_calls == 0 and not (
        _token_count(prompt_tokens) or _token_count(completion_tokens)
    ):
        return
    bucket = collector.by_kind.setdefault(kind, UsageBucket())
    bucket.calls += normalized_calls
    bucket.prompt_tokens += _token_count(prompt_tokens)
    bucket.completion_tokens += _token_count(completion_tokens)


def record_extraction_output(*, kind: str, source_event_id: str,
                             output: str | None, validation_errors: list | None = None) -> None:
    collector = _CURRENT_USAGE.get()
    if collector is None or not collector.capture_outputs:
        return
    if collector.model_outputs and collector.model_outputs[-1]["source_event_id"] != source_event_id:
        collector.model_outputs.clear()
    collector.model_outputs.append({"kind": kind, "source_event_id": source_event_id,
                                    "output": output, "validation_errors": validation_errors or []})
    # Covers the bounded review loop and existing network retries without keeping
    # an unbounded transcript of successful extractions.
    del collector.model_outputs[:-12]


@contextmanager
def collect_model_usage(*, capture_outputs: bool = False) -> Iterator[ModelUsage]:
    collector = ModelUsage(capture_outputs=capture_outputs)
    token = _CURRENT_USAGE.set(collector)
    try:
        yield collector
    finally:
        _CURRENT_USAGE.reset(token)
