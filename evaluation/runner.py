"""
评测运行器 - 自动化执行评测流程
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, AsyncContextManager, Awaitable, Callable, Dict, List, Optional

from mnemos.config.settings import settings
from mnemos.core.chat.answer_plan import interpretation_prompt
from mnemos.core.chat.service import (
    DEFAULT_CHAT_RECALL_LIMIT,
    SOURCE_RELATIVE_TIME_RULES,
    ChatService,
    EmptyModelReplyError,
    answer_availability_prompt,
    chat_evidence_budget,
    rejected_evidence_reply,
)
from mnemos.core.ingestion.extractor import MemoryExtractor
from mnemos.core.ingestion.persistence import MemoryPersistenceService
from mnemos.core.ingestion.service import IngestionService
from mnemos.core.ingestion.source_context import load_source_context_async
from mnemos.core.retrieval.evidence import MEMORY_CONTEXT_HEADER
from mnemos.core.retrieval.service import RecallService
from mnemos.storage.repositories.structured_memories import StructuredMemoryRepository
from mnemos.utils.model_usage import ModelUsage, collect_model_usage

from .baselines import ExternalOpenSourceBaseline
from .budget import AnswerEvidenceBudget, history_evidence
from .datasets.base import EvaluationDataset, Query, ScenarioType, WriteEvent
from .metrics.calculator import (
    EvaluationMetrics,
    MetricsCalculator,
    ScenarioMetrics,
)
from .metrics.matching import (
    answer_keyword_score as calculate_answer_keyword_score,
)
from .metrics.matching import (
    count_superseded_recalled,
    score_retrieval,
)
from .timeline import build_timeline

EVAL_AGENT_ID = "frontend-chat"


class EvaluationStopped(RuntimeError):
    """Stop between atomic operations after another user's replay failed."""


def prompt_at_as_of(system_prompt: str, query: Query) -> str:
    """Anchor relative time in offline answers to the dataset query time."""
    if query.as_of is None:
        return system_prompt
    return (
        f"{system_prompt}\n\n本题的查询时点是 {query.as_of.isoformat()}。"
        "问题中的‘现在’‘目前’指这个时点；若问题明确指定其他时间，"
        "按问题所指时间回答。不要用实际运行日期推断用户状态。"
    )


def recall_options_for_mode(mode: str) -> Dict[str, bool]:
    """Return the retrieval switches for one supported evaluation mode."""
    options: Dict[str, Dict[str, bool]] = {
        "full": {},
        "vector_only": {
            "enable_intent_routing": False,
            "enable_keyword": False,
            "enable_temporal": False,
            # A vector baseline searches the whole recorded memory corpus.
            # A static current-only filter would exclude the gold history
            # before ranking and confound this comparison with data access.
            "fixed_include_inactive": True,
        },
        "keyword_only": {
            "enable_intent_routing": False,
            "enable_semantic": False,
            "enable_temporal": False,
        },
        "no_intent": {
            "enable_intent_routing": False,
            "enable_source_evidence": True,
            "fixed_include_inactive": True,
        },
        "no_temporal": {"enable_temporal": False},
        "history_concat": {},
        "open_source": {},
    }
    if mode not in options:
        raise ValueError(f"不支持的评测模式: {mode}")
    return options[mode]


def estimate_usage_cost(usage: ModelUsage) -> Optional[float]:
    """Estimate evaluation cost using the configured provider for each model kind."""
    prices = {
        "extraction": (
            settings.eval_extraction_input_cost_per_million,
            settings.eval_extraction_output_cost_per_million,
        ),
        "intent": (
            settings.eval_intent_input_cost_per_million,
            settings.eval_intent_output_cost_per_million,
        ),
        "chat": (
            settings.eval_chat_input_cost_per_million,
            settings.eval_chat_output_cost_per_million,
        ),
    }
    providers = {
        role: settings.model_provider(role)[:2] for role in ("extraction", "intent", "chat")
    }
    pending = {
        role: bool(
            getattr(settings, f"{role}_base_url")
            and not getattr(settings, f"{role}_api_key")
        )
        for role in providers
    }

    def price_for(role: str) -> tuple[float, float]:
        explicit = (-1.0, -1.0) if pending[role] else prices[role]
        if all(value >= 0 for value in explicit):
            return explicit
        if any(value >= 0 for value in explicit):
            return explicit  # An incomplete price must not silently use another model's rate.
        if role != "extraction" and providers[role] == providers["extraction"]:
            extraction_price = (
                prices["extraction"] if not pending["extraction"] else (-1.0, -1.0)
            )
            if any(value >= 0 for value in extraction_price):
                return extraction_price
            if providers[role] == (
                settings.extraction_model,
                settings.openai_base_url,
            ):
                return (
                    settings.eval_input_cost_per_million,
                    settings.eval_output_cost_per_million,
                )
        if role == "chat" and providers[role] == providers["intent"]:
            intent_price = prices["intent"] if not pending["intent"] else (-1.0, -1.0)
            if any(value >= 0 for value in intent_price):
                return intent_price
        if providers[role] == (
            settings.extraction_model,
            settings.openai_base_url,
        ):
            return (
                settings.eval_input_cost_per_million,
                settings.eval_output_cost_per_million,
            )
        return -1, -1

    total = 0.0
    for role, bucket in usage.by_kind.items():
        if role == "embedding":
            cost = MetricsCalculator.estimate_cost(
                0, 0, bucket.prompt_tokens, 0, 0,
                settings.eval_embedding_cost_per_million,
            )
        elif role in prices or role in {"rerank", "citation_repair", "answer_scope_rewrite", "extraction_review"}:
            # Evidence selection uses intent; citation mapping uses chat.
            priced_role = (
                "intent" if role == "rerank"
                else "chat" if role in {"citation_repair", "answer_scope_rewrite"}
                else "extraction" if role == "extraction_review"
                else role
            )
            input_price, output_price = price_for(priced_role)
            cost = MetricsCalculator.estimate_cost(
                bucket.prompt_tokens, bucket.completion_tokens, 0,
                input_price, output_price, 0,
            )
        elif role == "baseline":
            cost = MetricsCalculator.estimate_cost(
                bucket.prompt_tokens, bucket.completion_tokens, 0,
                settings.eval_baseline_input_cost_per_million,
                settings.eval_baseline_output_cost_per_million,
                0,
            )
        else:
            return None
        if cost is None:
            return None
        total += cost
    return total


@dataclass
class QueryRunResult:
    """Auditable raw result for one evaluation query."""

    query: Query
    recalled_contents: List[str]
    recalled_source_event_ids: List[List[str]]
    recalled_validity: List[str]
    retrieval_intent: Optional[str]
    answer: str
    latency_ms: float
    is_success: bool
    recall_success: bool
    traceable_count: int
    invalid_count: int
    answer_keyword_score: Optional[float]
    error: Optional[str] = None
    failed_stage: Optional[str] = None
    retrieval_trace: Optional[dict[str, Any]] = None
    answer_citations: Optional[List[dict[str, Any]]] = None
    citation_repair_applied: bool = False
    citation_repair_diagnostic: Optional[dict[str, Any]] = None
    delivered_l0_sources: Optional[dict[str, List[str]]] = None
    answer_system_prompt: Optional[str] = None
    answer_generation_diagnostic: Optional[dict[str, Any]] = None


class EvaluationRunner:
    """评测运行器"""

    def __init__(
        self,
        ingestion_service: IngestionService,
        recall_service: RecallService,
        mode: str = "full",
        sync_extract: bool = True,
    ):
        """
        初始化评测运行器

        Args:
            ingestion_service: 写入服务
            recall_service: 召回服务
        """
        self.ingestion_service = ingestion_service
        self.recall_service = recall_service
        self.mode = mode
        self.sync_extract = sync_extract

        # 统计数据
        self.write_latencies: List[float] = []
        self.recall_latencies: List[float] = []
        self.model_usage = ModelUsage()
        self.event_history: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        self.source_event_ids: Dict[str, str] = {}
        self.external_baseline: Optional[ExternalOpenSourceBaseline] = None
        self.partial_result: Optional[dict[str, Any]] = None
        self._dataset: Optional[EvaluationDataset] = None
        self._results_by_id: Dict[str, QueryRunResult] = {}
        self._checkpoint_callback: Optional[Callable[[dict], Awaitable[None]]] = None
        self._current_stage = "initialization"
        self._current_event_id: Optional[str] = None
        self._current_source_event_id: Optional[str] = None
        self._current_query_id: Optional[str] = None
        self._committed_writes = 0
        self._stop_requested: Optional[Callable[[], bool]] = None
        self._user_concurrency = 1
        self._started_at: Optional[float] = None
        self._finished_at: Optional[float] = None

    async def run_evaluation(
        self,
        dataset: EvaluationDataset,
        wait_after_write: float = 0.1,
        verbose: bool = True,
        *,
        checkpoint: Optional[Callable[[dict], Awaitable[None]]] = None,
        user_concurrency: int = 1,
        runner_factory: Optional[Callable[[], AsyncContextManager["EvaluationRunner"]]] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
    ) -> EvaluationMetrics:
        """
        运行完整评测

        Args:
            dataset: 评测数据集
            wait_after_write: 写入后等待时间（秒），用于等待异步抽取完成
            verbose: 是否打印详细信息

        Returns:
            评测指标
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"开始评测: {dataset.name} v{dataset.version}")
            print(f"{'='*60}\n")

        if type(user_concurrency) is not int or not 1 <= user_concurrency <= 5:
            raise ValueError("评测用户并发数必须是 1 到 5 的整数")
        if user_concurrency > 1:
            if runner_factory is None or not self.sync_extract:
                raise ValueError("并发评测需要独立 runner/session 工厂和同步抽取")
            from .concurrent import run_user_concurrent

            return await run_user_concurrent(
                self, dataset, runner_factory, user_concurrency,
                wait_after_write, verbose, checkpoint,
            )

        self._reset_run(dataset, checkpoint, stop_requested)

        # Context-local metering captures actual provider usage from extraction,
        # embedding and answer generation. Nothing is inferred from text length.
        with collect_model_usage(capture_outputs=True) as usage:
            self.model_usage = usage
            try:
                await self._checkpoint()
                timeline = build_timeline(dataset.write_events, dataset.queries)
                if self.mode == "open_source":
                    if self.external_baseline is None:
                        self.external_baseline = ExternalOpenSourceBaseline()
                    await self.external_baseline.check_identity()
                for pending, query, visible in timeline:
                    self._check_stop()
                    self._current_query_id = query.query_id
                    if self.mode == "history_concat":
                        self._build_event_history(visible)
                    elif pending:
                        await self._run_write_phase(pending, wait_after_write, verbose)
                        await asyncio.sleep(wait_after_write * 2)
                    self._check_stop()
                    self._current_stage = "query"
                    self._current_event_id = self._current_source_event_id = None
                    result = (await self._run_recall_phase([query], verbose))[0]
                    self._results_by_id[query.query_id] = result
                    await self._checkpoint()
                    if verbose and len(self._results_by_id) % 5 == 0:
                        print(f"  已完成 {len(self._results_by_id)}/{len(dataset.queries)} 个查询")
                self._current_stage = "completed"
                self._finished_at = time.monotonic()
                self.partial_result = self._snapshot("completed")
            except Exception as error:
                self._finished_at = time.monotonic()
                self.partial_result = self._snapshot("failed", error)
                raise

        results = [self._results_by_id[query.query_id] for query in dataset.queries]
        metrics = self._calculate_metrics(dataset, results)
        if verbose:
            print(f"\n{'='*60}\n评测完成\n{'='*60}\n")
        return metrics

    def _reset_run(
        self,
        dataset: EvaluationDataset,
        checkpoint: Optional[Callable[[dict], Awaitable[None]]],
        stop_requested: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.write_latencies.clear()
        self.recall_latencies.clear()
        self.event_history.clear()
        self.source_event_ids.clear()
        self._dataset = dataset
        self._results_by_id.clear()
        self._checkpoint_callback = checkpoint
        self.partial_result = None
        self._current_stage = "initialization"
        self._current_event_id = self._current_source_event_id = self._current_query_id = None
        self._committed_writes = 0
        self.model_usage = ModelUsage()
        self._stop_requested = stop_requested
        self._user_concurrency = 1
        self._started_at = time.monotonic()
        self._finished_at = None

    def _check_stop(self) -> None:
        if self._stop_requested is not None and self._stop_requested():
            raise EvaluationStopped("其他用户的评测失败，已停止后续操作")

    def _snapshot(self, status: str, error: Optional[BaseException] = None) -> dict[str, Any]:
        assert self._dataset is not None
        results = [self._results_by_id[q.query_id] for q in self._dataset.queries
                   if q.query_id in self._results_by_id]
        result = self._calculate_metrics(self._dataset, results).to_dict()
        result["execution"] = {
            "status": status, "partial": status != "completed",
            "expected_queries": len(self._dataset.queries),
            "processed_queries": len(results),
            "remaining_queries": len(self._dataset.queries) - len(results),
            "committed_writes": self._committed_writes,
            "current_stage": self._current_stage,
            "event_id": self._current_event_id,
            "source_event_id": self._current_source_event_id,
            "query_id": self._current_query_id,
            "user_concurrency": self._user_concurrency,
            "scheduling": "per_user" if self._user_concurrency > 1 else "serial",
            "wall_time_ms": round(((self._finished_at or time.monotonic()) - self._started_at) * 1000, 2)
            if self._started_at is not None else None,
            "usage_scope": "successful_sdk_responses_including_failed_stages; not HTTP retries or platform billing",
        }
        if error is not None:
            result["execution"]["failure"] = {"type": type(error).__name__, "message": str(error)}
            result["execution"]["extraction_outputs"] = [
                dict(item) for item in self.model_usage.model_outputs
                if item["source_event_id"] == self._current_source_event_id
            ]
        return result

    async def _checkpoint(self) -> None:
        if self._dataset is None:
            return  # The write phase can also be exercised independently.
        self.partial_result = self._snapshot("running")
        if self._checkpoint_callback is not None:
            previous_stage = self._current_stage
            self._current_stage = "checkpoint"
            await self._checkpoint_callback(self.partial_result)
            self._current_stage = previous_stage

    def _build_event_history(self, events: List[WriteEvent]) -> None:
        self.event_history.clear()
        for event in sorted(events, key=lambda item: item.timestamp):
            role = str(event.content.get("role", "user"))
            text = event.content.get("text") or event.content.get("content")
            if role in {"user", "assistant"} and text:
                self.event_history[(event.tenant_id, event.user_id)].append(
                    {"role": role, "text": str(text), "timestamp": event.timestamp.isoformat()}
                )

    async def _run_write_phase(
        self,
        events: List[WriteEvent],
        wait_after_write: float,
        verbose: bool,
    ) -> None:
        """运行写入阶段"""
        for i, event in enumerate(events):
            self._check_stop()
            start_time = time.time()
            self._current_stage = "write"
            self._current_event_id = event.event_id
            self._current_source_event_id = None

            if self.mode == "open_source":
                assert self.external_baseline is not None
                await self.external_baseline.write(
                    event_id=event.event_id,
                    tenant_id=event.tenant_id,
                    user_id=event.user_id,
                    session_id=event.session_id,
                    content=event.content,
                    event_type=event.event_type,
                    metadata=event.metadata,
                    timestamp=event.timestamp,
                )
                self.write_latencies.append((time.time() - start_time) * 1000)
                self._committed_writes += 1
                await self._checkpoint()
                continue

            # 执行写入 (直接调用真实服务方法,散列 kwargs 入参)
            # 数据集 event_id 可为非 UUID 字符串；数据库自动生成 UUID，
            # 下方保留映射，供逐题结果追溯到数据集来源事件。
            raw_event, extraction_queued = await self.ingestion_service.write_raw_event_async(
                tenant_id=event.tenant_id,
                user_id=event.user_id,
                agent_id=EVAL_AGENT_ID,
                event_type=event.event_type,
                content=event.content,
                session_id=event.session_id,
                metadata=event.metadata,
            )
            # The ingest API records wall-clock time. Evaluation replays source
            # events from a dated dataset, so preserve their original L0 time.
            raw_event.created_at = event.timestamp
            await self.ingestion_service.session.flush()
            self.source_event_ids[str(raw_event.event_id)] = event.event_id
            self._current_source_event_id = str(raw_event.event_id)

            # 离线评测必须可重复，不依赖外部 Worker 的调度时机。
            if self.sync_extract and extraction_queued:
                queue_id = None
                try:
                    # A savepoint preserves L0 on failure while keeping an uncommitted
                    # queue entry invisible to background workers during sync replay.
                    async with self.ingestion_service.session.begin_nested():
                        queue_item = (
                            await self.ingestion_service.extraction_queue_repo.get_by_event_id_async(
                                raw_event.event_id
                            )
                        )
                        if queue_item is None or queue_item.id is None:
                            raise RuntimeError("评测同步抽取任务不存在")
                        queue_id = queue_item.id
                        await self.ingestion_service.extraction_queue_repo.mark_processing_async(
                            queue_item.id
                        )

                        current_memories = await StructuredMemoryRepository(
                            self.ingestion_service.session
                        ).get_valid_memories_async(
                            tenant_id=event.tenant_id,
                            user_id=event.user_id,
                            agent_id=raw_event.agent_id,
                            limit=settings.extraction_context_limit + 1,
                        )
                        if len(current_memories) > settings.extraction_context_limit:
                            raise ValueError(
                                "当前有效记忆超过抽取上下文上限；已停止写入以避免错误覆盖"
                            )
                        self._current_stage = "extraction"
                        extraction_result = await MemoryExtractor().extract_async(
                            raw_event,
                            current_memories=current_memories,
                            event_time=event.timestamp,
                            source_events=await load_source_context_async(
                                self.ingestion_service.session, current_memories,
                            ),
                        )
                        self._current_stage = "persistence"
                        await MemoryPersistenceService(
                            self.ingestion_service.session
                        ).store_async(
                            extraction_result.memories,
                            source_event_id=raw_event.event_id,
                            tenant_id=event.tenant_id,
                            user_id=event.user_id,
                            agent_id=raw_event.agent_id,
                            current_memories=current_memories,
                        )
                        await self.ingestion_service.extraction_queue_repo.mark_completed_async(
                            queue_item.id
                        )
                except Exception as exc:
                    if queue_id is not None:
                        await self.ingestion_service.extraction_queue_repo.mark_failed_async(
                            queue_id, str(exc), can_retry=False,
                        )
                    await self.ingestion_service.session.commit()
                    # L0 and the failed queue entry are committed even when no
                    # derived memory is accepted. Count only after commit succeeds.
                    self._committed_writes += 1
                    raise

            await self.ingestion_service.session.commit()

            # 记录延迟
            latency_ms = (time.time() - start_time) * 1000
            self.write_latencies.append(latency_ms)
            self._committed_writes += 1
            await self._checkpoint()

            if verbose and (i + 1) % 10 == 0:
                print(f"  已写入 {i + 1}/{len(events)} 条事件")

            # 等待一小段时间
            await asyncio.sleep(wait_after_write)

    async def _run_recall_phase(
        self,
        queries: List[Query],
        verbose: bool,
    ) -> List[QueryRunResult]:
        """
        运行召回阶段

        Returns:
            每个查询的可审计原始结果，包括召回、回答、失败阶段和延迟
        """
        results = []

        for i, query in enumerate(queries):
            start_time = time.time()
            is_success = True
            recalled_contents = []
            recalled_source_event_ids: List[List[str]] = []
            recalled_validity: List[str] = []
            retrieval_intent: Optional[str] = None
            retrieval_trace: dict[str, Any] = {}
            reply = ""
            traceable_count = 0
            invalid_count = 0
            answer_keyword_score: Optional[float] = None
            answer_citations: List[dict[str, Any]] = []
            citation_repair_applied = False
            citation_repair_diagnostic: Optional[dict[str, Any]] = None
            error: Optional[str] = None
            recall_success = False
            failed_stage: Optional[str] = None
            current_stage = "answer" if self.mode == "history_concat" else "recall"
            delivered_l0_sources = None
            answer_system_prompt = None
            chat_service = None

            try:
                chat_service = ChatService(self.ingestion_service.session)
                evidence_budget = AnswerEvidenceBudget(query.query_text)
                if self.mode == "history_concat":
                    answer_system_prompt = prompt_at_as_of(
                        answer_availability_prompt("disabled") + SOURCE_RELATIVE_TIME_RULES, query,
                    )
                    history = [
                        {"role": item["role"],
                         "text": f"[原始消息时间：{item['timestamp']}]\n{item['text']}"}
                        for item in self.event_history.get((query.tenant_id, query.user_id), [])
                    ]
                    history, budget_diagnostic = evidence_budget.fit_items(
                        history, history_evidence, keep_latest=True,
                    )
                    retrieval_trace["answer_evidence_budget"] = budget_diagnostic
                    budget_diagnostic.update(evidence_budget.check_context(
                        answer_system_prompt, query.query_text, history,
                    ))
                    reply, _usage = await chat_service._generate_reply(
                        answer_system_prompt,
                        query.query_text,
                        history,
                    )
                else:
                    if self.mode == "open_source":
                        assert self.external_baseline is not None
                        baseline_memories = await self.external_baseline.recall(
                            tenant_id=query.tenant_id,
                            user_id=query.user_id,
                            query=query.query_text,
                            limit=DEFAULT_CHAT_RECALL_LIMIT,
                        )
                        def render_baseline(items):
                            return (
                                MEMORY_CONTEXT_HEADER + "\n" + "\n".join(f"- {item.content}" for item in items)
                                if items else ""
                            )

                        baseline_memories, budget_diagnostic = evidence_budget.fit_items(
                            baseline_memories, render_baseline,
                        )
                        retrieval_trace["answer_evidence_budget"] = budget_diagnostic
                        recalled_contents = [item.content for item in baseline_memories]
                        recalled_source_event_ids = [
                            list(item.source_event_ids) for item in baseline_memories
                        ]
                        recalled_validity = ["unknown" for _ in baseline_memories]
                        traceable_count = sum(
                            1 for item in baseline_memories if item.traceable
                        )
                        memory_lines = [f"- {content}" for content in recalled_contents]
                        memory_block = (
                            MEMORY_CONTEXT_HEADER + "\n" + "\n".join(memory_lines)
                            if memory_lines
                            else ""
                        )
                        system_prompt = (
                            f"{answer_availability_prompt('completed')}\n\n{memory_block}"
                            if memory_block
                            else answer_availability_prompt("no_evidence")
                        )
                    else:
                        memories_with_evidence, intent, _confidence = (
                            await self.recall_service.recall_async(
                                query=query.query_text,
                                tenant_id=query.tenant_id,
                                user_id=query.user_id,
                                agent_id=EVAL_AGENT_ID,
                                limit=DEFAULT_CHAT_RECALL_LIMIT,
                                min_confidence=None,
                                token_budget=evidence_budget.limit,
                                as_of=query.as_of,
                                diagnostics=retrieval_trace,
                                complete_selected_evidence=True,
                            )
                        )
                        recalled_contents = [
                            mem.memory.content for mem in memories_with_evidence
                        ]
                        recalled_validity = [
                            "current" if mem.memory.valid_to is None else "historical"
                            for mem in memories_with_evidence
                        ]
                        retrieval_intent = intent.value
                        recalled_source_event_ids = [
                            [
                                self.source_event_ids.get(str(event_id), str(event_id))
                                for event_id in (mem.source_ref.event_ids or [])
                            ]
                            for mem in memories_with_evidence
                        ]
                        traceable_count = sum(
                            1 for mem in memories_with_evidence if mem.source_ref.event_ids
                        )
                        system_prompt, _preview = chat_service._build_system_prompt(
                            memories_with_evidence,
                            intent=intent,
                            as_of=query.as_of,
                            retrieval_status=retrieval_trace.get("retrieval_status"),
                        )
                        retrieval_trace["answer_evidence_budget"] = evidence_budget.record(_preview)
                        chat_service.last_visible_l0_sources = ChatService._visible_l0_sources(
                            memories_with_evidence, intent,
                        )
                        delivered_l0_sources = chat_service.last_visible_l0_sources

                    # Use dataset-defined stale facts for every system.  A baseline
                    # without an explicit validity flag must not receive an artificial
                    # zero stale-recall rate.
                    invalid_count = count_superseded_recalled(
                        query.metadata, recalled_contents
                    )

                    recall_success = True
                    current_stage = "answer"
                    rejected_reply = rejected_evidence_reply({
                        "status": retrieval_trace.get("retrieval_status"),
                    }) if self.mode != "open_source" else None
                    if rejected_reply is not None:
                        reply = rejected_reply
                    else:
                        answer_system_prompt = prompt_at_as_of(system_prompt, query)
                        plan = retrieval_trace.get("answer_plan") if self.mode != "open_source" else None
                        answer_system_prompt += interpretation_prompt(plan)
                        retrieval_trace["answer_evidence_budget"].update(evidence_budget.check_context(
                            answer_system_prompt, query.query_text, None,
                        ))
                        program_answer = getattr(chat_service, "_program_answer", None)
                        reply = program_answer(
                            plan, question=query.query_text, recalled=memories_with_evidence,
                            visible=delivered_l0_sources, as_of=query.as_of,
                        ) if self.mode != "open_source" and callable(program_answer) else None
                        if reply is None:
                            reply, _usage = await chat_service._generate_reply(
                                answer_system_prompt, query.query_text, history=None,
                            )
                    citation_parser = getattr(
                        chat_service, "_current_answer_citations", None,
                    ) or getattr(chat_service, "_answer_citations", None)
                    if self.mode != "open_source" and callable(citation_parser):
                        repair = getattr(chat_service, "_repair_missing_citations", None)
                        if rejected_reply is not None:
                            mark_rejected = getattr(chat_service, "_mark_rejected_evidence_citations", None)
                            if callable(mark_rejected):
                                mark_rejected()
                            citation_repair_diagnostic = getattr(chat_service, "citation_repair_diagnostic", None)
                        elif callable(repair):
                            reply, _repair_usage, citation_repair_applied = (
                                await repair(
                                    reply, memories_with_evidence,
                                    question=query.query_text,
                                    answer_plan=retrieval_trace.get("answer_plan"),
                                    intent=intent,
                                    temporal_focus=retrieval_trace.get("temporal_focus"),
                                    answer_target=retrieval_trace.get("answer_target"),
                                    evidence_block=_preview,
                                    visible_l0_sources=chat_service.last_visible_l0_sources,
                                    selection_requirements=retrieval_trace.get("selection_requirements", []),
                                    as_of=query.as_of,
                                )
                            )
                            citation_repair_diagnostic = getattr(
                                chat_service, "citation_repair_diagnostic", None,
                            )
                        answer_citations = citation_parser(
                            reply, memories_with_evidence,
                        )

                if not isinstance(reply, str) or not reply.strip():
                    raise EmptyModelReplyError("评测未得到有效答案正文")
                answer_keyword_score = calculate_answer_keyword_score(
                    reply, query.expected_answer_keywords
                )

            except EvaluationStopped:
                raise
            except Exception as e:
                if verbose:
                    print(f"  查询失败: {query.query_id} - {e}")
                is_success = False
                error = f"{type(e).__name__}: {e}"
                failed_stage = current_stage

            # 记录延迟
            latency_ms = (time.time() - start_time) * 1000
            self.recall_latencies.append(latency_ms)

            results.append(
                QueryRunResult(
                    query=query,
                    recalled_contents=recalled_contents,
                    recalled_source_event_ids=recalled_source_event_ids,
                    recalled_validity=recalled_validity,
                    retrieval_intent=retrieval_intent,
                    retrieval_trace=retrieval_trace or None,
                    answer=reply,
                    latency_ms=latency_ms,
                    is_success=is_success,
                    recall_success=recall_success,
                    traceable_count=traceable_count,
                    invalid_count=invalid_count,
                    answer_keyword_score=answer_keyword_score,
                    answer_citations=answer_citations,
                    citation_repair_applied=citation_repair_applied,
                    citation_repair_diagnostic=citation_repair_diagnostic,
                    delivered_l0_sources=delivered_l0_sources,
                    answer_system_prompt=answer_system_prompt,
                    answer_generation_diagnostic=getattr(chat_service, "answer_generation_diagnostic", None),
                    error=error,
                    failed_stage=failed_stage,
                )
            )

            if verbose and (i + 1) % 5 == 0:
                print(f"  已完成 {i + 1}/{len(queries)} 个查询")

        return results

    def _calculate_metrics(
        self,
        dataset: EvaluationDataset,
        results: List[QueryRunResult],
    ) -> EvaluationMetrics:
        """计算评测指标"""
        metrics = EvaluationMetrics(
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            total_queries=len(results),
            mode=self.mode,
            retrieval_applicable=self.mode != "history_concat",
        )

        # 全局统计
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        failed_count = 0
        empty_count = 0
        recalled_count = 0
        traceable_count = 0
        invalid_recalled_count = 0
        answer_scores: List[float] = []

        # 分场景统计
        scenario_stats: Dict[ScenarioType, Dict] = defaultdict(
            lambda: {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "total": 0,
                "latencies": [],
                "answer_scores": [],
            }
        )

        for result in results:
            query = result.query
            if not result.is_success:
                failed_count += 1

            scored_answer = result.answer_keyword_score
            if not result.is_success and query.expected_answer_keywords:
                scored_answer = 0.0
            if scored_answer is not None:
                answer_scores.append(scored_answer)

            # 历史拼接无检索阶段；拒答题无应召回的事实，两者都不进入检索 F1。
            if self.mode == "history_concat" or query.expected_abstention:
                tp = fp = fn = 0
                retrieval_result = None
            elif result.recall_success:
                if not result.recalled_contents:
                    empty_count += 1
                recalled_count += len(result.recalled_contents)
                traceable_count += result.traceable_count
                invalid_recalled_count += result.invalid_count
                tp, fp, fn = score_retrieval(
                    query.expected_memory_keywords,
                    result.recalled_contents,
                )
                retrieval_result = {
                    "success": True,
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "traceable_count": result.traceable_count,
                    "invalid_count": result.invalid_count,
                }
            else:
                tp = fp = 0
                fn = len(query.expected_memory_keywords)
                retrieval_result = {
                    "success": False,
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "traceable_count": 0,
                    "invalid_count": 0,
                }

            metrics.query_results.append(
                {
                    "query_id": query.query_id,
                    "scenario": query.scenario.value,
                    "query_text": query.query_text,
                    "as_of": query.as_of.isoformat() if query.as_of else None,
                    "expected_abstention": query.expected_abstention,
                    "gold_metadata": query.metadata,
                    "manual_answer_review_required": True,
                    "success": result.is_success,
                    "error": result.error,
                    "failed_stage": result.failed_stage,
                    "latency_ms": round(result.latency_ms, 2),
                    "expected_memory_keywords": query.expected_memory_keywords,
                    "recalled_contents": result.recalled_contents,
                    "recalled_source_event_ids": result.recalled_source_event_ids,
                    "recalled_validity": result.recalled_validity,
                    "retrieval_intent": result.retrieval_intent,
                    "retrieval_trace": result.retrieval_trace,
                    "answer": result.answer,
                    "answer_citations": result.answer_citations,
                    "citation_repair_applied": result.citation_repair_applied,
                    "citation_repair_diagnostic": result.citation_repair_diagnostic,
                    "delivered_l0_sources": result.delivered_l0_sources,
                    "answer_system_prompt": result.answer_system_prompt,
                    "answer_generation_diagnostic": result.answer_generation_diagnostic,
                    "expected_answer_keywords": query.expected_answer_keywords,
                    "answer_keyword_score": (
                        round(scored_answer, 4)
                        if scored_answer is not None
                        else None
                    ),
                    "retrieval": retrieval_result,
                }
            )

            # 全局累加
            true_positives += tp
            false_positives += fp
            false_negatives += fn

            # 场景累加
            scenario = query.scenario
            scenario_stats[scenario]["tp"] += tp
            scenario_stats[scenario]["fp"] += fp
            scenario_stats[scenario]["fn"] += fn
            scenario_stats[scenario]["total"] += 1
            scenario_stats[scenario]["latencies"].append(result.latency_ms)
            if scored_answer is not None:
                scenario_stats[scenario]["answer_scores"].append(
                    scored_answer
                )

        # 计算全局精度指标
        metrics.accuracy = MetricsCalculator.calculate_accuracy(
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
        )

        # 计算全局性能指标
        metrics.performance = MetricsCalculator.calculate_performance(
            self.recall_latencies
        )

        # 计算成本指标
        metrics.answer_keyword_accuracy = (
            sum(answer_scores) / len(answer_scores) if answer_scores else None
        )
        metrics.cost.total_llm_calls = sum(
            bucket.calls
            for kind, bucket in self.model_usage.by_kind.items()
            if kind != "embedding"
        )
        metrics.cost.usage_by_kind = {
            kind: {
                "calls": bucket.calls,
                "prompt_tokens": bucket.prompt_tokens,
                "completion_tokens": bucket.completion_tokens,
            }
            for kind, bucket in self.model_usage.by_kind.items()
        }
        generative_input = sum(
            bucket.prompt_tokens
            for kind, bucket in self.model_usage.by_kind.items()
            if kind != "embedding"
        )
        generative_output = sum(
            bucket.completion_tokens
            for kind, bucket in self.model_usage.by_kind.items()
            if kind != "embedding"
        )
        metrics.cost.total_input_tokens = generative_input
        metrics.cost.total_output_tokens = generative_output
        metrics.cost.estimated_cost_usd = estimate_usage_cost(self.model_usage)
        metrics.traceability_rate = (
            traceable_count / recalled_count if recalled_count else 0.0
        )
        metrics.invalid_memory_recall_rate = (
            invalid_recalled_count / recalled_count if recalled_count else 0.0
        )

        # 设置额外统计
        metrics.failed_queries = failed_count
        metrics.empty_results = empty_count
        metrics.unscored_abstentions = sum(
            result.query.expected_abstention for result in results
        )

        # 计算分场景指标
        for scenario, stats in scenario_stats.items():
            scenario_metrics = ScenarioMetrics(
                scenario=scenario,
                total_queries=stats["total"],
            )
            scenario_metrics.accuracy = MetricsCalculator.calculate_accuracy(
                true_positives=stats["tp"],
                false_positives=stats["fp"],
                false_negatives=stats["fn"],
            )
            scenario_metrics.performance = MetricsCalculator.calculate_performance(
                stats["latencies"]
            )
            scenario_metrics.answer_keyword_accuracy = (
                sum(stats["answer_scores"]) / len(stats["answer_scores"])
                if stats["answer_scores"]
                else None
            )
            metrics.by_scenario[scenario] = scenario_metrics

        return metrics
