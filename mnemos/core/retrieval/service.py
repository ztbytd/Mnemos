"""召回服务 - 整合多路召回、重排序、证据链组装

提供完整的记忆召回能力:
- 多路召回；异步路径共用数据库会话时顺序执行
- 结果融合与重排序
- 证据链组装
- Token budget 控制
"""

import asyncio
import json
import logging
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.config.settings import settings
from mnemos.core.references import MAX_SOURCE_CHARS, MAX_SOURCE_EVENTS
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    MemoryWithEvidence,
    minimum_source_preview_chars,
    render_evidence_context,
    source_preview_enabled,
)
from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import IntentClassifier, MemoryNeed, QueryIntent, TemporalFocus
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.retrievers.keyword import KeywordRetriever
from mnemos.core.retrieval.retrievers.semantic import SemanticRetriever
from mnemos.core.retrieval.retrievers.temporal import TemporalRetriever, TimeRange
from mnemos.core.retrieval.router import IntentRouter
from mnemos.storage.models import RawEvent, StructuredMemory
from mnemos.utils.token_budget import TokenCount, build_text_token_counter

logger = logging.getLogger(__name__)


class RecallService:
    """召回服务

    设计原则:
    - 多路召回 (语义 + 关键词 + 时序)
    - 使用 Reranker 融合排序
    - 附加完整证据链
    - 按 token budget 控制返回数量
    """

    max_selector_source_events = MAX_SOURCE_EVENTS
    max_selector_source_chars = MAX_SOURCE_CHARS

    def __init__(
        self,
        session: Session | AsyncSession,
        rerank_method: str = "rrf",
        rerank_k: int = 60,
        enable_intent_routing: bool = True,
        enable_semantic: bool = True,
        enable_keyword: bool = True,
        enable_temporal: bool = True,
        enable_source_evidence: bool | None = None,
        fixed_include_inactive: bool = False,
    ):
        """初始化召回服务

        Args:
            session: SQLAlchemy 会话
            rerank_method: 重排序方法 ("rrf" 或 "weighted")
            rerank_k: RRF 算法的 k 参数
            enable_intent_routing: 是否启用意图路由
            enable_source_evidence: 独立控制 L0 证据读取；省略时沿用原有模式行为
            fixed_include_inactive: 关闭路由时固定纳入历史记录候选
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

        # 初始化召回器
        self.enable_semantic = enable_semantic
        self.enable_keyword = enable_keyword
        self.enable_temporal = enable_temporal
        self.semantic_retriever = SemanticRetriever(session) if enable_semantic else None
        self.keyword_retriever = KeywordRetriever(session) if enable_keyword else None
        self.temporal_retriever = TemporalRetriever(session) if enable_temporal else None

        # 初始化重排序器
        self.reranker = MemoryReranker(k=rerank_k)
        self.rerank_method = rerank_method
        self.evidence_selector = EvidenceSelector()

        # 初始化证据链组装器
        self.evidence_assembler = EvidenceAssembler(session)

        # 初始化意图识别和路由
        self.enable_intent_routing = enable_intent_routing
        self.enable_source_evidence = (
            enable_intent_routing if enable_source_evidence is None else enable_source_evidence
        )
        self.fixed_include_inactive = fixed_include_inactive
        if enable_intent_routing:
            self.intent_classifier = IntentClassifier()
            self.intent_router = IntentRouter()
            logger.info("Intent routing enabled")
        else:
            self.intent_classifier = None
            self.intent_router = None
            logger.info("Intent routing disabled")

        logger.info(
            f"RecallService initialized with rerank_method={rerank_method}, k={rerank_k}"
        )

    @property
    def source_evidence_enabled(self) -> bool:
        """Source access is independent of query classification and routing."""
        return getattr(self, "enable_source_evidence", self.enable_intent_routing)

    @classmethod
    def _selector_source_event(cls, event: RawEvent) -> dict[str, Any]:
        original = json.dumps(event.content, ensure_ascii=False)
        is_excerpt = len(original) > cls.max_selector_source_chars
        content = event.content
        if is_excerpt:
            content = {
                "role": content.get("role") if isinstance(content, dict) else None,
                "source_excerpt": original[:cls.max_selector_source_chars],
            }
        message_time = getattr(event, "created_at", None)
        return {
            "event_id": str(event.event_id), "event_type": event.event_type,
            "content": content, "is_excerpt": is_excerpt,
            "message_time": message_time.isoformat() if message_time else None,
        }

    @classmethod
    def _review_source_payload(
        cls, ranked: list[tuple[StructuredMemory, float]],
        events: list[RawEvent],
    ) -> dict[int, list[dict[str, Any]]]:
        by_event_id = {event.event_id: event for event in events}
        return {
            memory.id: [
                cls._selector_source_event(event)
                for event_id in memory.source_event_ids
                if (event := by_event_id.get(event_id)) is not None
            ]
            for memory, _score in ranked
            if getattr(memory, "source_event_ids", None)
        }

    def _review_selector_sources(
        self,
        ranked: List[Tuple[StructuredMemory, float]],
        tenant_id: str, user_id: str, agent_id: str,
        as_of: datetime | None = None,
    ) -> dict[int, list[dict[str, Any]]]:
        event_ids = list(dict.fromkeys(
            event_id for memory, _score in ranked
            for event_id in getattr(memory, "source_event_ids", [])
        ))[:self.max_selector_source_events]
        if not event_ids:
            return {}
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        if as_of is not None:
            stmt = stmt.where(RawEvent.created_at <= as_of)
        events = list(self.session.execute(stmt).scalars().all())
        return self._review_source_payload(ranked, events)

    async def _review_selector_sources_async(
        self,
        ranked: List[Tuple[StructuredMemory, float]],
        tenant_id: str, user_id: str, agent_id: str,
        as_of: datetime | None = None,
    ) -> dict[int, list[dict[str, Any]]]:
        event_ids = list(dict.fromkeys(
            event_id for memory, _score in ranked
            for event_id in getattr(memory, "source_event_ids", [])
        ))[:self.max_selector_source_events]
        if not event_ids:
            return {}
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        if as_of is not None:
            stmt = stmt.where(RawEvent.created_at <= as_of)
        events = list((await self.session.execute(stmt)).scalars().all())
        return self._review_source_payload(ranked, events)

    @staticmethod
    def _needs_selector_sources(intent, focus, ranked, bridge_ids):
        del intent, focus, bridge_ids
        # Every full-mode semantic selection sees originals; wording is not a trigger.
        return bool(ranked)

    def _count_evidence_tokens(
        self, memories: List[MemoryWithEvidence], *, include_l0: bool = True,
    ) -> TokenCount:
        """Count the same evidence block that the answer prompt will render."""
        model = settings.model_provider("chat")[0]
        counter_key = (
            model, settings.chat_token_counter, settings.chat_tokenizer_path,
            settings.chat_tokenizer_model,
        )
        if getattr(self, "_token_counter_key", None) != counter_key:
            self._token_counter = build_text_token_counter(
                model=model, method=settings.chat_token_counter,
                tokenizer_path=settings.chat_tokenizer_path,
                tokenizer_model=settings.chat_tokenizer_model,
            )
            self._token_counter_key = counter_key
        evidence_text = (
            render_evidence_context(memories, include_l0=include_l0)
            if memories else ""
        )
        return self._token_counter.count(evidence_text)

    def _estimate_token_count(
        self, memories: List[MemoryWithEvidence], *, include_l0: bool = True,
    ) -> int:
        """Backward-compatible integer view of the configured evidence count."""
        return self._count_evidence_tokens(memories, include_l0=include_l0).tokens

    def _apply_token_budget(
        self,
        memories: List[MemoryWithEvidence],
        token_budget: int,
        *,
        include_l0: bool = False,
    ) -> List[MemoryWithEvidence]:
        """Keep the selected evidence set complete within the approximate budget.

        Args:
            memories: 排序后的记忆列表
            token_budget: token 预算上限

        Returns:
            List[MemoryWithEvidence]: 完整证据组；超出预算时不返回残缺组
        """
        if token_budget <= 0:
            return memories

        token_count = self._count_evidence_tokens(
            memories, include_l0=include_l0,
        )
        if token_count.tokens > token_budget:
            logger.info(
                "Selected evidence exceeds token budget: %s/%s tokens (%s), %s memories",
                token_count.tokens, token_budget, token_count.method, len(memories),
            )
            return []
        return memories

    def _fit_selected_evidence(
        self, memories: List[MemoryWithEvidence], token_budget: int,
        include_l0: bool,
    ) -> tuple[List[MemoryWithEvidence], bool]:
        """Shrink each selected L0 around whole relation sentences, or reject all."""
        if self._missing_required_sources(memories):
            return [], False
        spans = [
            (item, event,
             minimum_source_preview_chars(item, event),
             len(json.dumps(event.content, ensure_ascii=False)))
            for item in memories for event in getattr(item, "source_events", [])
        ] if include_l0 else []

        def set_ratio(ratio: int) -> None:
            for item in memories:
                item.source_preview_chars = None
                item.source_preview_chars_by_event = {}
            for item, event, minimum, full in spans:
                item.source_preview_chars_by_event[event.event_id] = (
                    minimum + (full - minimum) * ratio // 1_000_000
                )

        def fits(ratio: int) -> bool:
            set_ratio(ratio)
            return self._count_evidence_tokens(
                memories, include_l0=include_l0,
            ).tokens <= token_budget

        if not memories:
            return memories, False
        if token_budget <= 0 or fits(1_000_000):
            set_ratio(1_000_000)
            return memories, False
        if not spans or not fits(0):
            return [], bool(spans)
        low, high = 0, 1_000_000
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        set_ratio(low)
        return memories, low < 1_000_000

    @staticmethod
    def _missing_required_sources(memories: list[MemoryWithEvidence]) -> list[str]:
        return list(dict.fromkeys(
            str(value)
            for item in memories if getattr(item, "source_preview_required", False)
            for value in getattr(getattr(item, "source_ref", None), "event_ids", [])
            if str(value) not in {str(event.event_id) for event in getattr(item, "source_events", [])}
        ))

    @staticmethod
    def _filter_temporal_results(
        semantic_results: List[Tuple[StructuredMemory, float]],
        keyword_results: List[Tuple[StructuredMemory, float]],
        temporal_results: List[Tuple[StructuredMemory, float]],
        time_range: Optional[TimeRange],
    ) -> List[Tuple[StructuredMemory, float]]:
        """Prevent unbounded recency results from becoming unrelated candidates.

        An explicit time range is itself a retrieval constraint.  Without one,
        recency may rerank candidates found by semantic or keyword retrieval, but
        it must not add every recent memory to an otherwise relevance-based query.
        """
        if time_range is not None:
            return temporal_results

        relevant_ids = {
            memory.id for memory, _score in semantic_results + keyword_results
        }
        return [
            (memory, score)
            for memory, score in temporal_results
            if memory.id in relevant_ids
        ]

    @staticmethod
    def _apply_fact_time_focus(
        ranked: List[Tuple[StructuredMemory, float]],
        focus: TemporalFocus,
        as_of: Optional[datetime] = None,
        bridge_ids: set[int] | None = None,
    ) -> List[Tuple[StructuredMemory, float]]:
        """Use fact time only when the query's time perspective is explicit.

        Record version validity and fact time are distinct. Legacy unknown facts
        stay available; they are never silently relabelled from write time.
        An explicit as_of anchors present-state questions during offline replay.
        """
        if focus == TemporalFocus.CURRENT:
            reference_time = as_of if as_of is not None else datetime.now(UTC)
            preserved = bridge_ids or set()

            def current_claim(pair: Tuple[StructuredMemory, float]) -> bool:
                memory = pair[0]
                start = getattr(memory, "fact_valid_from", None)
                end = getattr(memory, "fact_valid_to", None)
                scope = getattr(memory, "fact_time_scope", None)
                status = getattr(memory, "assertion_status", None)
                # Plans/cancellations are current states about future events; a
                # completed past action may answer a current attribution question.
                current_status = scope == "future" and status in {"planned", "cancelled"}
                completed_action = scope == "past" and status == "completed"
                return (
                    memory.id in preserved
                    or (
                        (scope not in {"past", "future"} or current_status or completed_action)
                        and (start is None or start <= reference_time)
                        and (end is None or end > reference_time)
                    )
                )

            return [pair for pair in ranked if current_claim(pair)]
        if focus == TemporalFocus.PAST:
            return sorted(
                ranked,
                key=lambda pair: (
                    getattr(pair[0], "fact_time_scope", None) != "past"
                    and getattr(pair[0], "valid_to", None) is None
                ),
            )
        if focus == TemporalFocus.FUTURE:
            return sorted(
                ranked,
                key=lambda pair: getattr(pair[0], "fact_time_scope", None) != "future",
            )
        return ranked

    @staticmethod
    def _reference_context_candidates(ranked, answer_candidates, focus, entity_clues,
                                      max_candidates, as_of=None):
        del entity_clues
        current = answer_candidates[:max_candidates]
        answer_ids = {memory.id for memory, _ in answer_candidates}
        if focus != TemporalFocus.CURRENT:
            return current, set(), len(answer_candidates) <= max_candidates
        cutoff = as_of if as_of is not None else datetime.now(UTC)
        contexts = [pair for pair in ranked if pair[0].id not in answer_ids
                    and getattr(pair[0], "fact_time_scope", None) != "future"
                    and not any(value is not None and value > cutoff for value in
                                (getattr(pair[0], "fact_valid_from", None),
                                 getattr(pair[0], "event_time_from", None)))]
        capacity = min(4, max_candidates // 2, max_candidates - len(current))
        # Reserve bounded slots for historical premises without matching names/values.
        if contexts and capacity == 0:
            capacity = min(4, max_candidates // 2)
            current = current[:max_candidates - capacity]
            contexts = [pair for pair in ranked if pair[0].id not in answer_ids
                        and getattr(pair[0], "fact_time_scope", None) != "future"
                        and not any(value is not None and value > cutoff for value in
                                    (getattr(pair[0], "fact_valid_from", None),
                                     getattr(pair[0], "event_time_from", None)))]
        chosen = contexts[:capacity]
        return current + chosen, {memory.id for memory, _ in chosen}, (
            len(contexts) <= capacity and len(answer_candidates) <= len(current))


    @staticmethod
    def _candidate_diagnostics(
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Preserve route scores and time metadata for precision analysis."""
        return {
            route: [
                {
                    "id": memory.id,
                    "score": score,
                    "fact_time_scope": getattr(memory, "fact_time_scope", None),
                    "fact_valid_from": (
                        value.isoformat() if (value := getattr(memory, "fact_valid_from", None)) else None
                    ),
                    "fact_valid_to": (
                        value.isoformat() if (value := getattr(memory, "fact_valid_to", None)) else None
                    ),
                    "record_valid_to": (
                        value.isoformat() if (value := getattr(memory, "valid_to", None)) else None
                    ),
                }
                for memory, score in results
            ]
            for route, results in retrieval_results.items()
        }

    def recall(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        agent_id: str = "default",
        limit: int = 10,
        min_confidence: float | None = None,
        time_range: Optional[TimeRange] = None,
        token_budget: Optional[int] = None,
        weights: Optional[Dict[str, float]] = None,
        intent: Optional[QueryIntent] = None,
        as_of: Optional[datetime] = None,
        complete_selected_evidence: bool = False,
    ) -> Tuple[List[MemoryWithEvidence], QueryIntent, float]:
        """召回记忆 (同步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            min_confidence: 最低置信度过滤
            time_range: 时间范围过滤 (可选)
            token_budget: token 预算上限 (可选,默认从配置读取)
            weights: 各路召回的权重 (可选,覆盖意图路由的权重)
            intent: 指定意图 (可选,不指定则自动识别)
            as_of: 当前事实的判定时点 (可选,默认真实当前时间)；不回放记录版本

        Returns:
            Tuple[List[MemoryWithEvidence], QueryIntent, float]:
                (记忆列表, 识别的意图, 意图置信度)
        """
        logger.info(
            f"Recall started: query='{query[:50]}...', tenant={tenant_id}, "
            f"user={user_id}, limit={limit}"
        )

        # 1. 意图识别和路由
        intent_confidence = 1.0  # 默认置信度
        temporal_focus = TemporalFocus.UNKNOWN
        lookup_terms: list[str] = []
        entity_clues: tuple[str, ...] = ()
        answer_target: str | None = None
        include_historical_evidence = False
        memory_need = None
        if self.enable_intent_routing and intent is None:
            # 自动识别意图
            interpretation = self.intent_classifier.classify_detailed(query)
            intent, intent_confidence = interpretation.intent, interpretation.confidence
            temporal_focus = interpretation.temporal_focus
            lookup_terms = list(interpretation.lookup_clues)
            entity_clues = interpretation.entity_clues
            answer_target = interpretation.answer_target
            include_historical_evidence = interpretation.include_historical_evidence
            memory_need = getattr(interpretation, "memory_need", None)
            logger.info(
                f"Intent auto-detected: {intent.value} (confidence={intent_confidence:.2f})"
            )
        elif intent is None:
            # 未启用意图路由且未指定意图
            intent = QueryIntent.UNKNOWN
            logger.debug("Intent routing disabled, using UNKNOWN intent")
        else:
            # 使用用户指定的意图
            logger.info(f"Using user-specified intent: {intent.value}")

        # 2. 根据意图获取召回策略
        if self.enable_intent_routing:
            strategy = self.intent_router.route(intent, memory_need=memory_need)
            include_inactive = strategy.include_inactive or include_historical_evidence

            # 如果用户没有显式指定 min_confidence,使用策略中的配置
            if min_confidence is None:
                min_confidence = strategy.min_confidence
                logger.debug(f"Using strategy min_confidence: {min_confidence}")

            # 如果用户没有显式指定 weights,使用策略中的配置
            if weights is None:
                weights = strategy.to_weights_dict()
                logger.debug(f"Using strategy weights: {weights}")
        else:
            include_inactive = getattr(self, "fixed_include_inactive", False)
            # 未启用意图路由,使用默认权重
            if min_confidence is None:
                min_confidence = settings.min_confidence
            if weights is None:
                weights = {
                    "semantic": 1.0,
                    "keyword": 0.8,
                    "temporal": 0.5,
                }

        candidate_limit = (
            min(settings.max_recall_results, self.evidence_selector.max_candidates)
            if memory_need == MemoryNeed.PROBE else settings.max_recall_results
        )

        if self.enable_intent_routing and not strategy.retrieve_memory:
            logger.info("Skipping memory retrieval for %s intent", intent.value)
            return [], intent, intent_confidence

        # 3. 设置默认 token budget
        if token_budget is None:
            token_budget = settings.token_budget

        # 4. 多路召回
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]] = {}

        # 4.1 语义召回
        try:
            if self.semantic_retriever is None:
                raise RuntimeError("semantic retrieval disabled")
            # Extraction confidence filters memories after fusion; it is not a
            # query-to-memory cosine similarity threshold.
            semantic_results = self.semantic_retriever.retrieve(
                query=query,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                limit=candidate_limit,
                include_inactive=include_inactive,
            )
            retrieval_results["semantic"] = semantic_results
            logger.debug(f"Semantic retrieval: {len(semantic_results)} results")
        except Exception as e:
            if self.enable_semantic:
                logger.warning(f"Semantic retrieval failed: {e}")
            retrieval_results["semantic"] = []

        # 4.2 关键词召回
        try:
            if self.keyword_retriever is None:
                raise RuntimeError("keyword retrieval disabled")
            keyword_results = self.keyword_retriever.retrieve(
                query=query,
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                limit=candidate_limit,
                include_inactive=include_inactive,
                **({"terms": list(entity_clues) or lookup_terms} if entity_clues or lookup_terms else {}),
            )
            retrieval_results["keyword"] = keyword_results
            logger.debug(f"Keyword retrieval: {len(keyword_results)} results")
        except Exception as e:
            if self.enable_keyword:
                logger.warning(f"Keyword retrieval failed: {e}")
            retrieval_results["keyword"] = []

        # 4.3 时序召回
        try:
            if self.temporal_retriever is None:
                raise RuntimeError("temporal retrieval disabled")
            temporal_results = self.temporal_retriever.retrieve(
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                time_range=time_range,
                limit=candidate_limit,
                include_inactive=include_inactive,
            )
            retrieval_results["temporal"] = temporal_results
            logger.debug(f"Temporal retrieval: {len(temporal_results)} results")
        except Exception as e:
            if self.enable_temporal:
                logger.warning(f"Temporal retrieval failed: {e}")
            retrieval_results["temporal"] = []

        retrieval_results["temporal"] = self._filter_temporal_results(
            retrieval_results["semantic"],
            retrieval_results["keyword"],
            retrieval_results["temporal"],
            time_range,
        )

        # 5. 重排序
        reranked_results = self.reranker.rerank(
            retrieval_results=retrieval_results,
            weights=weights,
            method=self.rerank_method,
        )
        bridge_ids: set[int] = set()

        # 6. 置信度过滤
        filtered_results = [
            (memory, score)
            for memory, score in reranked_results
            if memory.confidence >= min_confidence
        ]
        pre_time_results = filtered_results
        filtered_results = self._apply_fact_time_focus(
            filtered_results, temporal_focus, as_of, bridge_ids
        )
        selector = getattr(self, "evidence_selector", None)
        selection_status = "skipped"
        if selector is not None:
            selector_input, context_only_ids, reference_context_complete = self._reference_context_candidates(
                pre_time_results, filtered_results, temporal_focus, entity_clues, selector.max_candidates, as_of,
            ) if self.source_evidence_enabled else (filtered_results[:selector.max_candidates], set(), True)
            review_sources = (
                self._review_selector_sources(
                    selector_input, tenant_id, user_id, agent_id, as_of,
                )
                if self.source_evidence_enabled and self._needs_selector_sources(
                    intent, temporal_focus, selector_input, bridge_ids,
                ) else {}
            )
            selected, selection_status = selector.select(
                query, answer_target, temporal_focus,
                selector_input, bridge_ids,
                **({"source_events_by_candidate": review_sources} if self.source_evidence_enabled else {}),
                **({"context_only_ids": context_only_ids,
                    "reference_context_complete": reference_context_complete}
                   if context_only_ids or not reference_context_complete else {}),
            )
            if selection_status in {"selected", "partial", "contradicted"}:
                filtered_results = selected
            elif filtered_results:
                logger.warning("Evidence selection %s; withholding unverified candidates", selection_status)
                filtered_results = []
        logger.debug(
            f"After confidence filter (>={min_confidence}): {len(filtered_results)} results"
        )

        # A verified answer may require every selected answer and bridge memory.
        evidence_limit_exceeded = (
            not complete_selected_evidence
            and selection_status in {"selected", "partial", "contradicted"}
            and len(filtered_results) > limit
        )
        top_results = [] if evidence_limit_exceeded else (
            filtered_results if complete_selected_evidence else filtered_results[:limit]
        )

        # 8. 组装证据链
        memories_with_evidence = self.evidence_assembler.assemble(top_results)
        roles = getattr(selector, "last_selection_roles", {}) if selector is not None else {}
        for item in memories_with_evidence:
            item.evidence_role = roles.get(getattr(item.memory, "id", None), "unknown")
            item.reviewed_source_quotes = getattr(selector, "last_source_quotes", {}).get(getattr(item.memory, "id", None), {})
            item.source_preview_required = bool(review_sources.get(getattr(item.memory, "id", None))) if selector is not None else False
        for item in memories_with_evidence:
            item.support_status = {"partial": "partial", "contradiction": "contradicted"}.get(
                item.evidence_role,
                selection_status if item.evidence_role == "unknown" and selection_status in {"partial", "contradicted"} else "selected",
            )

        # Read scoped L0 for citation spans; REVIEW excerpts also enter budget.
        if memories_with_evidence and self.source_evidence_enabled:
            memories_with_evidence = self.evidence_assembler.attach_source_events(
                memories_with_evidence, tenant_id, user_id, agent_id,
                **({"as_of": as_of} if as_of is not None else {}),
            )
        include_l0 = (
            self.source_evidence_enabled
            and source_preview_enabled(intent.value, len(memories_with_evidence), memories_with_evidence)
        )
        final_results, _compressed = self._fit_selected_evidence(
            memories_with_evidence, token_budget, include_l0,
        )

        logger.info(
            f"Recall completed: {len(final_results)} memories returned, "
            f"estimated tokens: {self._estimate_token_count(final_results)}, "
            f"intent: {intent.value}"
        )

        return final_results, intent, intent_confidence

    async def recall_async(
        self,
        query: str,
        tenant_id: str,
        user_id: str,
        agent_id: str = "default",
        limit: int = 10,
        min_confidence: float | None = None,
        time_range: Optional[TimeRange] = None,
        token_budget: Optional[int] = None,
        weights: Optional[Dict[str, float]] = None,
        intent: Optional[QueryIntent] = None,
        as_of: Optional[datetime] = None,
        diagnostics: Optional[dict[str, Any]] = None,
        complete_selected_evidence: bool = False,
    ) -> Tuple[List[MemoryWithEvidence], QueryIntent, float]:
        """召回记忆 (异步)

        Args:
            query: 查询文本
            tenant_id: 租户 ID
            user_id: 用户 ID
            limit: 返回数量限制
            min_confidence: 最低置信度过滤
            time_range: 时间范围过滤 (可选)
            token_budget: token 预算上限 (可选)
            weights: 各路召回的权重 (可选,覆盖意图路由的权重)
            intent: 指定意图 (可选,不指定则自动识别)
            as_of: 当前事实的判定时点 (可选,默认真实当前时间)；不回放记录版本

        Returns:
            Tuple[List[MemoryWithEvidence], QueryIntent, float]:
                (记忆列表, 识别的意图, 意图置信度)
        """
        recall_started_at = perf_counter()
        logger.info(
            f"Recall started: query='{query[:50]}...', tenant={tenant_id}, "
            f"user={user_id}, limit={limit}"
        )

        # 1. 意图识别和路由
        intent_confidence = 1.0  # 默认置信度
        temporal_focus = TemporalFocus.UNKNOWN
        lookup_terms: list[str] = []
        entity_clues: tuple[str, ...] = ()
        answer_target: str | None = None
        include_historical_evidence = False
        memory_need = None
        prepared_embedding: list[float] | BaseException | None = None
        classification_diagnostic = {"status": "explicit" if intent is not None else "disabled"}
        if self.enable_intent_routing and intent is None:
            # 自动识别意图
            if self.semantic_retriever is not None:
                interpretation, prepared_embedding = await asyncio.gather(
                    self.intent_classifier.classify_detailed_async(query),
                    self.semantic_retriever.embedding_service.generate_embedding_async(
                        query
                    ),
                    return_exceptions=True,
                )
                if isinstance(interpretation, BaseException):
                    raise interpretation
            else:
                interpretation = await self.intent_classifier.classify_detailed_async(
                    query
                )
            intent, intent_confidence = interpretation.intent, interpretation.confidence
            temporal_focus = interpretation.temporal_focus
            lookup_terms = list(interpretation.lookup_clues)
            entity_clues = interpretation.entity_clues
            answer_target = interpretation.answer_target
            include_historical_evidence = interpretation.include_historical_evidence
            memory_need = getattr(interpretation, "memory_need", None)
            classification_diagnostic = {
                "status": getattr(interpretation, "classification_status", "model"),
                "reason": getattr(interpretation, "classification_reason", None),
                "error_type": getattr(interpretation, "classification_error_type", None),
                "response": getattr(interpretation, "classification_response", None),
                "confidence": intent_confidence,
            }
            logger.info(
                f"Intent auto-detected: {intent.value} (confidence={intent_confidence:.2f})"
            )
        elif intent is None:
            # 未启用意图路由且未指定意图
            intent = QueryIntent.UNKNOWN
            logger.debug("Intent routing disabled, using UNKNOWN intent")
        else:
            # 使用用户指定的意图
            logger.info(f"Using user-specified intent: {intent.value}")
        if diagnostics is not None:
            diagnostics.update({
                "temporal_focus": temporal_focus.value,
                "intent_classification": classification_diagnostic,
                "memory_need": memory_need.value if memory_need is not None else None,
                "lookup_clues": lookup_terms,
                "entity_clues": list(entity_clues),
                "answer_target": answer_target,
                "include_historical_evidence": include_historical_evidence,
            })

        # 2. 根据意图获取召回策略
        if self.enable_intent_routing:
            strategy = self.intent_router.route(intent, memory_need=memory_need)
            include_inactive = strategy.include_inactive or include_historical_evidence

            # 如果用户没有显式指定 min_confidence,使用策略中的配置
            if min_confidence is None:
                min_confidence = strategy.min_confidence
                logger.debug(f"Using strategy min_confidence: {min_confidence}")

            # 如果用户没有显式指定 weights,使用策略中的配置
            if weights is None:
                weights = strategy.to_weights_dict()
                logger.debug(f"Using strategy weights: {weights}")
        else:
            include_inactive = getattr(self, "fixed_include_inactive", False)
            # 未启用意图路由,使用默认权重
            if min_confidence is None:
                min_confidence = settings.min_confidence
            if weights is None:
                weights = {
                    "semantic": 1.0,
                    "keyword": 0.8,
                    "temporal": 0.5,
                }

        candidate_limit = (
            min(settings.max_recall_results, self.evidence_selector.max_candidates)
            if memory_need == MemoryNeed.PROBE else settings.max_recall_results
        )

        if self.enable_intent_routing and not strategy.retrieve_memory:
            if diagnostics is not None:
                diagnostics["retrieval_status"] = "skipped_by_intent"
                diagnostics["retrieval_candidates"] = {
                    "semantic": [], "keyword": [], "temporal": [],
                }
                diagnostics["selected_candidate_ids"] = []
            logger.info("Skipping memory retrieval for %s intent", intent.value)
            return [], intent, intent_confidence

        # 3. 设置默认 token budget
        if token_budget is None:
            token_budget = settings.token_budget
        intent_route_ms = (perf_counter() - recall_started_at) * 1000

        # 4. 多路召回（同一 AsyncSession 上顺序执行）
        retrieval_results: Dict[str, List[Tuple[StructuredMemory, float]]] = {}

        # 三路检索共用一个 AsyncSession，数据库操作必须串行执行。
        retrieval_errors: list[str] = []
        async def run_semantic():
            if self.semantic_retriever is None:
                return []
            try:
                if isinstance(prepared_embedding, BaseException):
                    raise prepared_embedding
                embedding_arg = (
                    {"query_embedding": prepared_embedding}
                    if prepared_embedding is not None
                    else {}
                )
                # Keep candidate similarity independent of extraction confidence.
                return await self.semantic_retriever.retrieve_async(
                    query=query,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    limit=candidate_limit,
                    include_inactive=include_inactive,
                    **embedding_arg,
                )
            except Exception as e:
                logger.warning(f"Semantic retrieval failed: {e}")
                retrieval_errors.append("semantic")
                return []

        async def run_keyword():
            if self.keyword_retriever is None:
                return []
            try:
                return await self.keyword_retriever.retrieve_async(
                    query=query,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    limit=candidate_limit,
                    include_inactive=include_inactive,
                    **({"terms": list(entity_clues) or lookup_terms} if entity_clues or lookup_terms else {}),
                )
            except Exception as e:
                logger.warning(f"Keyword retrieval failed: {e}")
                retrieval_errors.append("keyword")
                return []

        async def run_temporal():
            if self.temporal_retriever is None:
                return []
            try:
                return await self.temporal_retriever.retrieve_async(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    time_range=time_range,
                    limit=candidate_limit,
                    include_inactive=include_inactive,
                )
            except Exception as e:
                logger.warning(f"Temporal retrieval failed: {e}")
                retrieval_errors.append("temporal")
                return []

        semantic_started_at = perf_counter()
        semantic_results = await run_semantic()
        semantic_ms = (perf_counter() - semantic_started_at) * 1000

        keyword_started_at = perf_counter()
        keyword_results = await run_keyword()
        keyword_ms = (perf_counter() - keyword_started_at) * 1000

        temporal_started_at = perf_counter()
        temporal_results = await run_temporal()
        if diagnostics is not None:
            diagnostics["raw_temporal_candidate_ids"] = [
                memory.id for memory, _ in temporal_results
            ]

        temporal_results = self._filter_temporal_results(
            semantic_results,
            keyword_results,
            temporal_results,
            time_range,
        )
        temporal_ms = (perf_counter() - temporal_started_at) * 1000

        retrieval_results["semantic"] = semantic_results
        retrieval_results["keyword"] = keyword_results
        retrieval_results["temporal"] = temporal_results
        if diagnostics is not None:
            diagnostics["retrieval_candidates"] = self._candidate_diagnostics(retrieval_results)
            diagnostics["failed_retrieval_routes"] = retrieval_errors

        logger.debug(
            f"Retrieval completed: semantic={len(semantic_results)}, "
            f"keyword={len(keyword_results)}, temporal={len(temporal_results)}"
        )

        # 5. 重排序
        rank_filter_started_at = perf_counter()
        reranked_results = self.reranker.rerank(
            retrieval_results=retrieval_results,
            weights=weights,
            method=self.rerank_method,
        )
        if diagnostics is not None:
            diagnostics["raw_ranked_candidate_ids"] = [memory.id for memory, _ in reranked_results]
        bridge_ids: set[int] = set()
        if diagnostics is not None:
            diagnostics["ranked_candidate_ids"] = [memory.id for memory, _ in reranked_results]
            diagnostics["bridge_candidate_ids"] = []
            diagnostics["expanded_candidate_ids"] = [memory.id for memory, _ in reranked_results]

        # 6. 置信度过滤
        filtered_results = [
            (memory, score)
            for memory, score in reranked_results
            if memory.confidence >= min_confidence
        ]
        if diagnostics is not None:
            diagnostics["post_confidence_candidate_ids"] = [
                memory.id for memory, _ in filtered_results
            ]
        pre_time_results = filtered_results
        filtered_results = self._apply_fact_time_focus(
            filtered_results, temporal_focus, as_of, bridge_ids
        )
        selector = getattr(self, "evidence_selector", None)
        selector_input, context_only_ids, reference_context_complete = (
            self._reference_context_candidates(
                pre_time_results, filtered_results, temporal_focus, entity_clues, selector.max_candidates, as_of,
            ) if selector is not None and self.source_evidence_enabled else (
                filtered_results[:selector.max_candidates] if selector is not None else [], set(), True,
            )
        )
        if diagnostics is not None:
            diagnostics["post_fact_time_candidate_ids"] = [
                memory.id for memory, _ in filtered_results
            ]
            diagnostics["pre_evidence_selection_candidate_ids"] = [
                memory.id for memory, _ in selector_input
            ]
            diagnostics["reference_context_candidate_ids"] = sorted(context_only_ids)
            diagnostics["reference_context_complete"] = reference_context_complete
        had_candidates = bool(filtered_results)
        selection_status = "skipped"
        if selector is not None:
            review_sources = (
                await self._review_selector_sources_async(
                    selector_input, tenant_id, user_id, agent_id, as_of,
                )
                if self.source_evidence_enabled and self._needs_selector_sources(
                    intent, temporal_focus, selector_input, bridge_ids,
                ) else {}
            )
            if diagnostics is not None and intent == QueryIntent.REVIEW:
                diagnostics["review_selector_l0_candidate_ids"] = sorted(
                    memory_id for memory_id, events in review_sources.items() if events
                )
            selected, selection_status = await selector.select_async(
                query, answer_target, temporal_focus,
                selector_input, bridge_ids,
                **({"source_events_by_candidate": review_sources} if self.source_evidence_enabled else {}),
                **({"context_only_ids": context_only_ids,
                    "reference_context_complete": reference_context_complete}
                   if context_only_ids or not reference_context_complete else {}),
            )
            if selection_status in {"selected", "partial", "contradicted"}:
                filtered_results = selected
                if had_candidates and not selected:
                    selection_status = "selected_empty"
            elif had_candidates:
                logger.warning(
                    "Evidence selection %s; withholding unverified candidates",
                    selection_status,
                )
                filtered_results = []
        if diagnostics is not None:
            diagnostics["evidence_selector_status"] = selection_status
            diagnostics["answer_plan"] = getattr(selector, "last_answer_plan", None)
            diagnostics["answer_plan_error"] = getattr(selector, "last_answer_plan_error", None)
            diagnostics["evidence_selector_review"] = getattr(selector, "last_diagnostic", {})
            diagnostics["selection_requirements"] = getattr(
                selector, "last_requirement_coverage", [],
            ) if selector is not None else []
            diagnostics["partial_candidate_ids"] = (
                [memory.id for memory, _ in filtered_results
                 if getattr(selector, "last_selection_roles", {}).get(memory.id) == "partial"]
            )
            diagnostics["contradicting_candidate_ids"] = (
                [memory.id for memory, _ in filtered_results
                 if getattr(selector, "last_selection_roles", {}).get(memory.id) == "contradiction"]
            )
            diagnostics["post_evidence_selection_candidate_ids"] = [
                memory.id for memory, _ in filtered_results
            ]
            diagnostics["selected_candidate_ids"] = [
                memory.id for memory, _ in (
                    filtered_results if complete_selected_evidence
                    else filtered_results[:limit]
                )
            ]
        logger.debug(
            f"After confidence filter (>={min_confidence}): {len(filtered_results)} results"
        )

        evidence_limit_exceeded = (
            not complete_selected_evidence
            and selection_status in {"selected", "partial", "contradicted"}
            and len(filtered_results) > limit
        )
        top_results = [] if evidence_limit_exceeded else (
            filtered_results if complete_selected_evidence else filtered_results[:limit]
        )
        rank_filter_ms = (perf_counter() - rank_filter_started_at) * 1000

        # 8. 组装证据链
        evidence_started_at = perf_counter()
        memories_with_evidence = await self.evidence_assembler.assemble_async(
            top_results
        )
        roles = getattr(selector, "last_selection_roles", {}) if selector is not None else {}
        for item in memories_with_evidence:
            item.evidence_role = roles.get(getattr(item.memory, "id", None), "unknown")
            item.reviewed_source_quotes = getattr(selector, "last_source_quotes", {}).get(getattr(item.memory, "id", None), {})
            item.source_preview_required = bool(review_sources.get(getattr(item.memory, "id", None))) if selector is not None else False
        for item in memories_with_evidence:
            item.support_status = {"partial": "partial", "contradiction": "contradicted"}.get(
                item.evidence_role,
                selection_status if item.evidence_role == "unknown" and selection_status in {"partial", "contradicted"} else "selected",
            )
        evidence_ms = (perf_counter() - evidence_started_at) * 1000

        # Read scoped L0 for citation spans; REVIEW excerpts also enter budget.
        if memories_with_evidence and self.source_evidence_enabled:
            memories_with_evidence = await self.evidence_assembler.attach_source_events_async(
                memories_with_evidence, tenant_id, user_id, agent_id,
                **({"as_of": as_of} if as_of is not None else {}),
            )
        include_l0 = (
            self.source_evidence_enabled
            and source_preview_enabled(intent.value, len(memories_with_evidence), memories_with_evidence)
        )
        final_results, compressed = self._fit_selected_evidence(
            memories_with_evidence, token_budget, include_l0,
        )
        missing_required_sources = self._missing_required_sources(memories_with_evidence)
        if diagnostics is not None:
            evidence_count = self._count_evidence_tokens(
                memories_with_evidence, include_l0=include_l0,
            )
            diagnostics["evidence_token_count"] = evidence_count.tokens
            diagnostics["evidence_token_count_method"] = evidence_count.method
            diagnostics["evidence_token_count_model"] = settings.model_provider("chat")[0]
            diagnostics["evidence_token_count_exact_request"] = (
                evidence_count.exact_request_count
            )
            diagnostics["evidence_limit_exceeded"] = evidence_limit_exceeded
            diagnostics["source_preview_compressed"] = compressed and bool(final_results)
            diagnostics["shortened_l0_source_event_ids"] = [
                event.event_id
                for item in final_results
                for event in getattr(item, "source_events", [])
                if include_l0 and item.source_preview_chars_by_event.get(
                    event.event_id, len(json.dumps(event.content, ensure_ascii=False))
                ) < len(json.dumps(event.content, ensure_ascii=False))
            ]
            diagnostics["evidence_budget_exceeded"] = bool(
                memories_with_evidence and not final_results and not missing_required_sources
            )
            diagnostics["missing_l0_source_event_ids"] = [
                str(event_id)
                for item in memories_with_evidence
                for event_id in getattr(
                    getattr(item, "source_ref", None), "event_ids", []
                )
                if str(event_id) not in {
                    event.event_id for event in getattr(item, "source_events", [])
                }
            ] if include_l0 else []
            diagnostics["final_candidate_ids"] = [
                item.memory.id for item in final_results
            ]
            diagnostics["required_l0_source_event_count"] = sum(
                len(getattr(getattr(item, "source_ref", None), "event_ids", []))
                for item in memories_with_evidence
            ) if include_l0 else 0
            diagnostics["read_l0_source_event_count"] = sum(
                len(getattr(item, "source_events", []))
                for item in memories_with_evidence
            ) if include_l0 else 0
            diagnostics["delivered_l0_source_event_count"] = sum(
                len(getattr(item, "source_events", [])) for item in final_results
            ) if include_l0 else 0
            diagnostics["source_event_count"] = diagnostics[
                "delivered_l0_source_event_count"
            ]
            diagnostics["retrieval_status"] = (
                "partial_verification" if final_results and getattr(selector, "last_diagnostic", {}).get("coverage") == "incomplete"
                else "insufficient_evidence" if final_results and selection_status == "partial"
                and not self.source_evidence_enabled
                and not any(item.evidence_role == "answer" for item in final_results)
                else "completed" if final_results
                else "evidence_over_limit" if evidence_limit_exceeded
                else "evidence_unavailable" if missing_required_sources
                else "evidence_over_budget" if diagnostics["evidence_budget_exceeded"]
                else "no_evidence" if selection_status == "selected_empty"
                else "evidence_unavailable" if had_candidates and selection_status in {"failed", "skipped"}
                else "recall_failed" if retrieval_errors and len(retrieval_errors) == sum(
                    retriever is not None for retriever in (
                        self.semantic_retriever, self.keyword_retriever, self.temporal_retriever,
                    )
                )
                else "no_candidates" if not had_candidates
                else "no_evidence"
            )

        total_ms = (perf_counter() - recall_started_at) * 1000
        if total_ms >= settings.ops_slow_request_ms:
            other_ms = max(
                0.0,
                total_ms
                - sum(
                    (
                        intent_route_ms,
                        semantic_ms,
                        keyword_ms,
                        temporal_ms,
                        rank_filter_ms,
                        evidence_ms,
                    )
                ),
            )
            logger.info(
                "Slow recall stages (ms): total=%.2f intent_route=%.2f "
                "semantic=%.2f keyword=%.2f temporal=%.2f "
                "rank_filter=%.2f evidence=%.2f other=%.2f",
                total_ms,
                intent_route_ms,
                semantic_ms,
                keyword_ms,
                temporal_ms,
                rank_filter_ms,
                evidence_ms,
                other_ms,
            )

        logger.info(
            f"Recall completed: {len(final_results)} memories returned, "
            f"estimated tokens: {self._estimate_token_count(final_results)}, "
            f"intent: {intent.value}"
        )

        return final_results, intent, intent_confidence
