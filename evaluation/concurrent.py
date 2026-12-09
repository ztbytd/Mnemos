"""Bounded user replays with independent runners and serialized checkpoints."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import replace
from typing import Any, AsyncContextManager, Awaitable, Callable

from mnemos.utils.model_usage import ModelUsage, UsageBucket

from .baselines import ExternalOpenSourceBaseline
from .baselines.external_open_source import BaselineMemory
from .datasets.base import EvaluationDataset
from .metrics.calculator import EvaluationMetrics
from .runner import EvaluationRunner, EvaluationStopped
from .timeline import build_timeline

UserKey = tuple[str, str]
RunnerFactory = Callable[[], AsyncContextManager[EvaluationRunner]]
Checkpoint = Callable[[dict[str, Any]], Awaitable[None]]


def split_by_user(dataset: EvaluationDataset) -> dict[UserKey, EvaluationDataset]:
    """Preserve each tenant/user's source times and query order."""
    if len({q.query_id for q in dataset.queries}) != len(dataset.queries):
        raise ValueError("评测 query_id 必须唯一")
    if len({e.event_id for e in dataset.write_events}) != len(dataset.write_events):
        raise ValueError("评测 event_id 必须唯一")
    keys = dict.fromkeys((item.tenant_id, item.user_id) for item in [*dataset.write_events, *dataset.queries])
    groups: dict[UserKey, EvaluationDataset] = {}
    for key in keys:
        subset = replace(
            dataset,
            write_events=[e for e in dataset.write_events if (e.tenant_id, e.user_id) == key],
            queries=[q for q in dataset.queries if (q.tenant_id, q.user_id) == key],
        )
        # Validate all timelines before starting any provider request. A write
        # belonging to a user without a visible query must not be silently lost.
        build_timeline(subset.write_events, subset.queries)
        groups[key] = subset
    return groups


class _SerializedBaseline(ExternalOpenSourceBaseline):
    """The pinned wrapper meters global deltas over one local Mem0 store.

    Its write/search operations must not overlap. Answer generation remains
    concurrent; provider usage returned by Mem0 belongs to exactly one caller.
    """

    def __init__(self, stop_requested: Callable[[], bool]) -> None:
        super().__init__()
        self._lock = asyncio.Lock()
        self._identity: dict[str, Any] | None = None
        self._stop_requested = stop_requested

    async def check_identity(self) -> dict[str, Any]:
        async with self._lock:
            if self._identity is None:
                self._identity = await super().check_identity()
            return self._identity

    async def write(self, **kwargs: Any) -> None:
        async with self._lock:
            if self._stop_requested():
                raise EvaluationStopped("其他用户的评测失败，已停止后续基线操作")
            return await super().write(**kwargs)

    async def recall(self, **kwargs: Any) -> list[BaselineMemory]:
        async with self._lock:
            if self._stop_requested():
                raise EvaluationStopped("其他用户的评测失败，已停止后续基线操作")
            return await super().recall(**kwargs)


async def run_user_concurrent(
    parent: EvaluationRunner,
    dataset: EvaluationDataset,
    runner_factory: RunnerFactory,
    concurrency: int,
    wait_after_write: float,
    verbose: bool,
    checkpoint: Checkpoint | None,
) -> EvaluationMetrics:
    parent._reset_run(dataset, checkpoint)
    parent._user_concurrency = concurrency
    children: dict[UserKey, EvaluationRunner] = {}
    states: dict[UserKey, str] = {}
    failures: list[tuple[UserKey, Exception]] = []
    stopped = asyncio.Event()
    checkpoint_lock = asyncio.Lock()
    groups: dict[UserKey, EvaluationDataset] = {}

    def note_failure(key: UserKey, error: Exception) -> None:
        stopped.set()
        states[key] = "failed"
        failures.append((key, error))

    def snapshot(status: str = "running", error: BaseException | None = None) -> dict[str, Any]:
        # Read live completed state while no await can interleave this merge.
        # SDK collectors are task-local, never shared between user replays.
        parent.write_latencies = [v for child in children.values() for v in child.write_latencies]
        parent.recall_latencies = [v for child in children.values() for v in child.recall_latencies]
        parent._results_by_id = {qid: row for child in children.values()
                                 for qid, row in child._results_by_id.items()}
        parent.source_event_ids = {key: value for child in children.values()
                                   for key, value in child.source_event_ids.items()}
        parent._committed_writes = sum(child._committed_writes for child in children.values())
        usage = ModelUsage()
        for child in children.values():
            for kind, bucket in child.model_usage.by_kind.items():
                total = usage.by_kind.setdefault(kind, UsageBucket())
                total.calls += bucket.calls
                total.prompt_tokens += bucket.prompt_tokens
                total.completion_tokens += bucket.completion_tokens
        parent.model_usage = usage
        parent._current_stage = "draining" if stopped.is_set() else "concurrent"
        parent._current_event_id = parent._current_source_event_id = parent._current_query_id = None
        if failures:
            first = children.get(failures[0][0])
            if first is not None:
                for field in ("_current_stage", "_current_event_id", "_current_source_event_id", "_current_query_id"):
                    setattr(parent, field, getattr(first, field))
        if status == "completed":
            parent._current_stage = "completed"
        result = parent._snapshot(status, error)
        execution = result["execution"]
        execution["effective_user_concurrency"] = min(concurrency, len(groups))
        execution["baseline_operation_concurrency"] = 1 if parent.mode == "open_source" else None
        execution["user_progress"] = []
        for key, subset in groups.items():
            child = children.get(key)
            execution["user_progress"].append({
                "tenant_id": key[0], "user_id": key[1],
                "status": states.get(key, "not_started" if stopped.is_set() else "queued"),
                "expected_queries": len(subset.queries),
                "processed_queries": len(child._results_by_id) if child else 0,
                "committed_writes": child._committed_writes if child else 0,
                "current_stage": child._current_stage if child else None,
                "query_id": child._current_query_id if child else None,
            })
        if failures:
            execution["failures"] = []
            for key, failure in failures:
                child = children.get(key)
                detail = child._snapshot("failed", failure)["execution"] if child else {
                    "failure": {"type": type(failure).__name__, "message": str(failure)},
                }
                execution["failures"].append({"tenant_id": key[0], "user_id": key[1], **detail})
            # Retain the legacy first-failure fields alongside all user failures.
            execution["extraction_outputs"] = execution["failures"][0].get("extraction_outputs", [])
        return result

    async def publish(_child_result: dict[str, Any] | None = None) -> None:
        async with checkpoint_lock:
            parent.partial_result = snapshot()
            if checkpoint is not None:
                await checkpoint(parent.partial_result)

    async def worker(pending: deque[tuple[UserKey, EvaluationDataset]], baseline: _SerializedBaseline | None) -> None:
        while pending and not stopped.is_set():
            key, subset = pending.popleft()
            states[key] = "running"
            try:
                async with runner_factory() as child:
                    if child is parent or any(child is other for other in children.values()):
                        raise ValueError("并发任务必须使用独立的评测 runner")
                    if child.mode != parent.mode or not child.sync_extract:
                        raise ValueError("并发任务的模式或同步抽取配置不一致")
                    children[key] = child
                    if baseline is not None:
                        child.external_baseline = baseline
                    try:
                        await child.run_evaluation(
                            subset, wait_after_write=wait_after_write, verbose=False,
                            checkpoint=publish, stop_requested=stopped.is_set,
                        )
                    except EvaluationStopped:
                        states[key] = "stopped"
                    except Exception as error:
                        # Signal before closing the DB session: no queued user
                        # may start while a failed session is being rolled back.
                        note_failure(key, error)
                    else:
                        states[key] = "completed"
            except Exception as error:
                note_failure(key, error)
            try:
                await publish()
            except Exception as error:
                note_failure(key, error)

    try:
        groups = split_by_user(dataset)
        await publish()
        baseline = _SerializedBaseline(stopped.is_set) if parent.mode == "open_source" else None
        pending = deque(groups.items())
        tasks = [asyncio.create_task(worker(pending, baseline))
                 for _ in range(min(concurrency, len(groups)))]
        # A failing user never cancels an in-flight SDK response/DB commit in
        # another user. Drain the current operation, then stop at its boundary.
        batch = asyncio.gather(*tasks)
        try:
            await asyncio.shield(batch)
        except asyncio.CancelledError:
            stopped.set()
            await batch
            raise
        parent._finished_at = time.monotonic()
        if failures:
            parent.partial_result = snapshot("failed", failures[0][1])
            raise failures[0][1]
        parent.partial_result = snapshot("completed")
        if verbose:
            print(f"评测完成：{len(parent._results_by_id)}/{len(dataset.queries)} 个查询，用户并发上限 {concurrency}")
        return parent._calculate_metrics(dataset, [parent._results_by_id[q.query_id] for q in dataset.queries])
    except (Exception, asyncio.CancelledError) as error:
        parent._finished_at = time.monotonic()
        parent.partial_result = snapshot("failed", error)
        raise
