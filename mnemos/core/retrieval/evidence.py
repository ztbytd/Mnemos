"""证据链组装器 - 为召回结果附加证据信息

为召回的记忆附加 source_ref 和 confidence,确保可追溯性
"""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from mnemos.storage.models import RawEvent, StructuredMemory

logger = logging.getLogger(__name__)

MEMORY_CONTEXT_HEADER = (
    "以下是关于当前用户的候选记忆证据；顺序是检索排序，不代表事实新旧或真实性："
)
FACT_TIME_LABELS = {
    "past": "过去事实",
    "current": "陈述时的当前状态",
    "future": "明确描述将来",
    "atemporal": "不依赖时间的事实",
    "unknown": "未提供明确时间",
}
ASSERTION_STATUS_LABELS = {
    "planned": "计划，尚不代表已经发生",
    "possible": "可能，尚未确定",
    "conditional": "有条件成立",
    "completed": "事件已完成",
    "cancelled": "计划已取消",
}


def source_preview_enabled(
    intent: str, selected_count: int, memories: list["MemoryWithEvidence"] | None = None,
) -> bool:
    """Deliver source text whenever selection depended on that original text."""
    return (
        intent == "review" or (intent == "history" and selected_count > 1)
        or any(getattr(item, "source_preview_required", False) for item in (memories or []))
    )


def _source_json(event: "SourceEvent") -> str:
    return json.dumps(event.content, ensure_ascii=False)


def _required_source_range(
    item: "MemoryWithEvidence", event: "SourceEvent", original: str,
) -> tuple[int, int]:
    """Keep whole sentences containing every located fact in this source."""
    ranges = []
    reviewed = getattr(item, "reviewed_source_quotes", {}) or {}
    # Full-mode selection supplies semantically reviewed quotations. Budgeting
    # locates those exact bytes; lexical alignment cannot replace their premises.
    quotes = reviewed.get(event.event_id, []) if reviewed else [
        span.quote for span in getattr(item, "source_spans", [])
        if span.event_id == event.event_id and span.match != "source_link"
    ]
    for text in quotes:
        quote = json.dumps(text, ensure_ascii=False)[1:-1]
        position = original.find(quote)
        if position < 0:
            return 0, len(original)
        start = position
        while start > 0 and original[start - 1] not in "。！？.!?":
            start -= 1
        end = position + len(quote)
        while end < len(original) and original[end] not in "。！？.!?":
            end += 1
        if end < len(original):
            end += 1
        ranges.append((start, end))
    if not ranges:
        return 0, len(original)
    return min(start for start, _ in ranges), max(end for _, end in ranges)


def source_event_excerpt(
    item: "MemoryWithEvidence", event: "SourceEvent", max_chars: int | None,
) -> tuple[str, bool]:
    """Show a source slice that preserves the entire located relation sentence."""
    original = _source_json(event)
    if max_chars is None or len(original) <= max_chars:
        return original, False
    required_start, required_end = _required_source_range(item, event, original)
    required_length = required_end - required_start
    if max_chars < required_length:
        max_chars = required_length
    if max_chars >= len(original):
        return original, False
    spare = max_chars - required_length
    start = max(0, required_start - spare // 2)
    start = min(start, len(original) - max_chars)
    end = start + max_chars
    return ("…" if start else "") + original[start:end] + ("…" if end < len(original) else ""), True


def format_source_event_preview(
    item: "MemoryWithEvidence", event: "SourceEvent", max_chars: int | None,
) -> str:
    """Shared rendering for evidence budgeting and the answer prompt."""
    visible_content, is_excerpt = source_event_excerpt(item, event, max_chars)
    role = event.content.get("role") if isinstance(event.content, dict) else None
    return (
        f"  L0 原始事件{'节选' if is_excerpt else ''} {event.event_id}"
        f" ({event.event_type}, role={role}, {event.created_at.isoformat()}): "
        f"{visible_content}"
    )


def minimum_source_preview_chars(
    item: "MemoryWithEvidence", event: "SourceEvent",
) -> int:
    """Minimum visible text needed for the whole located relation."""
    original = _source_json(event)
    start, end = _required_source_range(item, event, original)
    return end - start


def render_evidence_context(
    memories: List["MemoryWithEvidence"], *, include_l0: bool,
    as_of: datetime | None = None,
) -> str:
    """One evidence rendering shared by the answer prompt and its budget."""
    lines: list[str] = []
    for item in memories:
        memory = item.memory
        valid_to = getattr(memory, "valid_to", None)
        record_status = (
            "记录未撤销" if valid_to is None else
            "记录已失效" if as_of is not None else
            f"记录已失效于 {valid_to.isoformat()}"
        )
        scope = getattr(memory, "fact_time_scope", None) or "unknown"
        fact_time = FACT_TIME_LABELS.get(scope, FACT_TIME_LABELS["unknown"])
        status = ASSERTION_STATUS_LABELS.get(getattr(memory, "assertion_status", None))
        fact_from = getattr(memory, "fact_valid_from", None)
        fact_to = getattr(memory, "fact_valid_to", None)
        fact_period = f"; 事实始于 {fact_from.isoformat()}" if fact_from is not None else ""
        if fact_to is not None:
            fact_period += f"; 事实止于 {fact_to.isoformat()}"
        event_from = getattr(memory, "event_time_from", None)
        event_to = getattr(memory, "event_time_to", None)
        event_period = f"; 事件始于 {event_from.isoformat()}" if event_from is not None else ""
        if event_to is not None:
            event_period += f"; 事件止于 {event_to.isoformat()}"
        support_label = {
            "partial": "部分支持; ",
            "contradicted": "相反证据; ",
        }.get(getattr(item, "support_status", "selected"), "")
        lines.append(
            f"- [{support_label}{getattr(memory, 'memory_type', 'fact')}; "
            f"{record_status}; {fact_time}{fact_period}"
            f"{'; ' + status if status else ''}{event_period}] "
            f"{memory.content}"
            + (f" (证据ID={memory.id}; 作用={getattr(item, 'evidence_role', 'unknown')})"
               if getattr(memory, "id", None) is not None else "")
        )
        if not include_l0:
            continue
        expected_ids = list(getattr(getattr(item, "source_ref", None), "event_ids", []))
        available_ids = {event.event_id for event in getattr(item, "source_events", [])}
        missing_ids = [str(event_id) for event_id in expected_ids
                       if str(event_id) not in available_ids]
        if missing_ids:
            lines.append(
                "  L0 来源未读取到: " + ", ".join(missing_ids)
                + "；不能将这些来源视作已核验原文。"
            )
        caps = getattr(item, "source_preview_chars_by_event", {}) or {}
        for event in getattr(item, "source_events", []):
            lines.append(format_source_event_preview(
                item, event,
                caps.get(event.event_id, getattr(item, "source_preview_chars", None)),
            ))
    return MEMORY_CONTEXT_HEADER + "\n" + "\n".join(lines)


@dataclass
class SourceReference:
    """证据来源引用"""

    event_ids: List[str]  # 原始事件 ID 列表
    created_at: datetime  # 记忆创建时间


@dataclass
class SourceEvent:
    """An unmodified L0 event linked to a selected memory."""

    event_id: str
    event_type: str
    content: Dict[str, Any]
    created_at: datetime


@dataclass
class SourceSpan:
    """An exact slice of a named field in one original source event."""

    event_id: str
    field: str
    start: int
    end: int
    quote: str
    match: Literal["value", "memory_content", "lexical_overlap", "source_link"]


@dataclass
class ValidPeriod:
    """有效期区间"""

    valid_from: datetime  # 生效时间
    valid_to: Optional[datetime]  # 失效时间 (None 表示当前有效)


@dataclass
class MemoryWithEvidence:
    """带证据链的记忆"""

    memory: StructuredMemory  # 记忆对象
    score: float  # 召回分数
    source_ref: SourceReference  # 证据来源
    confidence: float  # 置信度
    valid_period: ValidPeriod  # 有效期
    source_events: List[SourceEvent] = field(default_factory=list)
    source_spans: List[SourceSpan] = field(default_factory=list)
    evidence_role: Literal["answer", "bridge", "partial", "contradiction", "unknown"] = "unknown"
    support_status: Literal["selected", "partial", "contradicted"] = "selected"
    source_preview_chars: int | None = None
    source_preview_chars_by_event: Dict[str, int] = field(default_factory=dict)
    source_preview_required: bool = False
    reviewed_source_quotes: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class SourceEventDetail:
    """源事件详细信息 (用于 L0 下钻)"""

    event_id: str
    event_type: str
    content: Dict[str, Any]  # 原始内容
    context: Optional[List[Dict[str, Any]]]  # 上下文（前后消息）
    created_at: datetime
    metadata: Optional[Dict[str, Any]]


@dataclass
class ConflictChainNode:
    """冲突链节点"""

    memory_id: str
    content: str
    memory_type: str
    confidence: float
    valid_from: datetime
    valid_to: Optional[datetime]
    supersedes_id: Optional[int]
    superseded_by_id: Optional[int]
    created_at: datetime


class EvidenceAssembler:
    """证据链组装器

    设计原则:
    - 为每条召回记忆附加完整的证据信息
    - 确保可追溯到 L0 原始事件
    - 附加置信度和有效期信息
    """

    def __init__(self, session: Session | AsyncSession):
        """初始化证据链组装器

        Args:
            session: SQLAlchemy 会话 (同步或异步)
        """
        self.session = session
        self.is_async = isinstance(session, AsyncSession)

    @staticmethod
    def _attach_source_events(
        memories: List[MemoryWithEvidence], events: List[RawEvent],
        tenant_id: str, user_id: str, agent_id: str,
    ) -> List[MemoryWithEvidence]:
        """Keep each memory's source order and never attach unrelated events."""
        by_id = {
            event.event_id: event for event in events
            if (event.tenant_id, event.user_id, event.agent_id)
            == (tenant_id, user_id, agent_id)
        }
        for item in memories:
            item.source_events = [
                SourceEvent(
                    event_id=str(event.event_id),
                    event_type=event.event_type,
                    content=event.content,
                    created_at=event.created_at,
                )
                for event_id in item.memory.source_event_ids
                if (event := by_id.get(event_id)) is not None
            ]
            item.source_spans = [
                self_span
                for event in item.source_events
                if (self_span := EvidenceAssembler._source_span(item.memory, event)) is not None
            ]
        return memories

    @staticmethod
    def _source_span(memory: StructuredMemory, event: SourceEvent) -> SourceSpan | None:
        """Locate a real substring, never synthesize a source quotation."""
        if not isinstance(event.content, dict):
            return None
        raw_text = event.content.get("text")
        if isinstance(raw_text, str):
            field_name, text = "text", raw_text
        else:
            field_name = "content_json"
            text = json.dumps(event.content, ensure_ascii=False)
        if not text:
            return None
        structured = getattr(memory, "structured_data", None)
        value = structured.get("value") if isinstance(structured, dict) else None
        terms = [
            (value, "value"),
            (getattr(memory, "content", None), "memory_content"),
        ]
        for term, match in terms:
            if isinstance(term, str) and term and term in text:
                position = text.find(term)
                # Preserve a small amount of context around the exact match.
                start = max(0, position - 80)
                end = min(len(text), position + len(term) + 80)
                return SourceSpan(event.event_id, field_name, start, end,
                                  text[start:end], match)
        memory_text = getattr(memory, "content", None)
        if isinstance(memory_text, str) and memory_text:
            # A normalized memory value may differ from the source wording.
            # Locate a source sentence by substantial literal overlap, while
            # retaining the weaker match type for later semantic review.
            minimum = max(6, (len(memory_text) + 3) // 4)
            best: tuple[int, int, int] | None = None
            tied = False
            for sentence in re.finditer(r"[^。！？.!?\r\n]+[。！？.!?]?", text):
                candidate = sentence.group().strip()
                if not candidate:
                    continue
                if len(memory_text) * len(candidate) > 1_000_000:
                    continue
                overlap = SequenceMatcher(
                    None, memory_text, candidate, autojunk=False,
                ).find_longest_match()
                if overlap.size < minimum:
                    continue
                if best is None or overlap.size > best[0]:
                    best = overlap.size, sentence.start(), sentence.end()
                    tied = False
                elif overlap.size == best[0]:
                    tied = True
            if best is not None and not tied:
                _length, start, end = best
                return SourceSpan(event.event_id, field_name, start, end,
                                  text[start:end], "lexical_overlap")
        end = min(len(text), 500)
        return SourceSpan(event.event_id, field_name, 0, end,
                          text[:end], "source_link")

    def attach_source_events(
        self, memories: List[MemoryWithEvidence],
        tenant_id: str, user_id: str, agent_id: str,
        *, as_of: datetime | None = None,
    ) -> List[MemoryWithEvidence]:
        """Read original events only for final selected memories in this scope."""
        event_ids = list(dict.fromkeys(
            event_id for item in memories for event_id in item.memory.source_event_ids
        ))
        if not event_ids:
            return memories
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        if as_of is not None:
            stmt = stmt.where(RawEvent.created_at <= as_of)
        events = list(self.session.execute(stmt).scalars().all())
        return self._attach_source_events(
            memories, events, tenant_id, user_id, agent_id,
        )

    async def attach_source_events_async(
        self, memories: List[MemoryWithEvidence],
        tenant_id: str, user_id: str, agent_id: str,
        *, as_of: datetime | None = None,
    ) -> List[MemoryWithEvidence]:
        """Async equivalent of the scoped L0 read."""
        event_ids = list(dict.fromkeys(
            event_id for item in memories for event_id in item.memory.source_event_ids
        ))
        if not event_ids:
            return memories
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        if as_of is not None:
            stmt = stmt.where(RawEvent.created_at <= as_of)
        events = list((await self.session.execute(stmt)).scalars().all())
        return self._attach_source_events(
            memories, events, tenant_id, user_id, agent_id,
        )

    def assemble(
        self,
        memories_with_scores: List[tuple[StructuredMemory, float]],
    ) -> List[MemoryWithEvidence]:
        """组装证据链 (同步)

        Args:
            memories_with_scores: (记忆, 分数) 列表

        Returns:
            List[MemoryWithEvidence]: 带证据链的记忆列表
        """
        results: List[MemoryWithEvidence] = []

        for memory, score in memories_with_scores:
            # 构建 source_ref
            source_ref = SourceReference(
                event_ids=[str(event_id) for event_id in memory.source_event_ids],
                created_at=memory.created_at,
            )

            # 构建 valid_period
            valid_period = ValidPeriod(
                valid_from=memory.valid_from,
                valid_to=memory.valid_to,
            )

            # 构建带证据链的记忆
            memory_with_evidence = MemoryWithEvidence(
                memory=memory,
                score=score,
                source_ref=source_ref,
                confidence=memory.confidence,
                valid_period=valid_period,
            )

            results.append(memory_with_evidence)

        logger.info(f"Assembled evidence for {len(results)} memories")
        return results

    async def assemble_async(
        self,
        memories_with_scores: List[tuple[StructuredMemory, float]],
    ) -> List[MemoryWithEvidence]:
        """组装证据链 (异步)

        Args:
            memories_with_scores: (记忆, 分数) 列表

        Returns:
            List[MemoryWithEvidence]: 带证据链的记忆列表
        """
        results: List[MemoryWithEvidence] = []

        for memory, score in memories_with_scores:
            # 构建 source_ref
            source_ref = SourceReference(
                event_ids=[str(event_id) for event_id in memory.source_event_ids],
                created_at=memory.created_at,
            )

            # 构建 valid_period
            valid_period = ValidPeriod(
                valid_from=memory.valid_from,
                valid_to=memory.valid_to,
            )

            # 构建带证据链的记忆
            memory_with_evidence = MemoryWithEvidence(
                memory=memory,
                score=score,
                source_ref=source_ref,
                confidence=memory.confidence,
                valid_period=valid_period,
            )

            results.append(memory_with_evidence)

        logger.info(f"Assembled evidence for {len(results)} memories")
        return results

    def get_source_events(
        self,
        memory: StructuredMemory,
    ) -> List[RawEvent]:
        """获取记忆的原始事件 (同步)

        用于 L0 下钻,追溯记忆的原始来源

        Args:
            memory: 结构化记忆

        Returns:
            List[RawEvent]: 原始事件列表
        """
        session = self.session  # type: ignore

        # 查询原始事件
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(memory.source_event_ids)
        )

        result = session.execute(stmt)
        events = list(result.scalars().all())

        logger.debug(
            f"Retrieved {len(events)} source events for memory {memory.memory_id}"
        )

        return events

    async def get_source_events_async(
        self,
        memory: StructuredMemory,
    ) -> List[RawEvent]:
        """获取记忆的原始事件 (异步)

        Args:
            memory: 结构化记忆

        Returns:
            List[RawEvent]: 原始事件列表
        """
        session = self.session  # type: ignore

        # 查询原始事件
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(memory.source_event_ids)
        )

        result = await session.execute(stmt)
        events = list(result.scalars().all())

        logger.debug(
            f"Retrieved {len(events)} source events for memory {memory.memory_id}"
        )

        return events

    def trace_conflict_chain(
        self,
        memory: StructuredMemory,
    ) -> List[StructuredMemory]:
        """追溯冲突链路 (同步)

        返回当前记忆的完整冲突历史 (被替代的旧记忆列表)

        Args:
            memory: 结构化记忆

        Returns:
            List[StructuredMemory]: 冲突链路 (从旧到新)
        """
        session = self.session  # type: ignore
        chain: List[StructuredMemory] = []

        # 向前追溯 (找到所有被当前记忆替代的旧记忆)
        current = memory
        while current.supersedes_id is not None:
            stmt = select(StructuredMemory).where(
                StructuredMemory.id == current.supersedes_id
            )
            result = session.execute(stmt)
            old_memory = result.scalar_one_or_none()

            if old_memory:
                chain.insert(0, old_memory)  # 插入到链路头部
                current = old_memory
            else:
                break

        logger.debug(
            f"Traced conflict chain for memory {memory.memory_id}: "
            f"{len(chain)} superseded memories"
        )

        return chain

    async def trace_conflict_chain_async(
        self,
        memory: StructuredMemory,
    ) -> List[StructuredMemory]:
        """追溯冲突链路 (异步)

        Args:
            memory: 结构化记忆

        Returns:
            List[StructuredMemory]: 冲突链路 (从旧到新)
        """
        session = self.session  # type: ignore
        chain: List[StructuredMemory] = []

        # 向前追溯
        current = memory
        while current.supersedes_id is not None:
            stmt = select(StructuredMemory).where(
                StructuredMemory.id == current.supersedes_id
            )
            result = await session.execute(stmt)
            old_memory = result.scalar_one_or_none()

            if old_memory:
                chain.insert(0, old_memory)
                current = old_memory
            else:
                break

        logger.debug(
            f"Traced conflict chain for memory {memory.memory_id}: "
            f"{len(chain)} superseded memories"
        )

        return chain

    async def get_source_events_with_context_async(
        self,
        event_ids: List[UUID],
        context_window: int = 2,
        *,
        tenant_id: str,
        user_id: str,
        agent_id: str,
    ) -> List[SourceEventDetail]:
        """获取源事件及其上下文 (异步)

        上下文帮助人工判断抽取是否准确

        Args:
            event_ids: 源事件 ID 列表
            context_window: 上下文窗口大小 (前后各取 N 条消息), 默认 2

        Returns:
            List[SourceEventDetail]: 源事件详细信息列表
        """
        if not event_ids:
            return []

        session = self.session  # type: ignore

        # 1. 查询源事件本身
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        result = await session.execute(stmt)
        scoped_events = [
            event for event in result.scalars().all()
            if (event.tenant_id, event.user_id, event.agent_id)
            == (tenant_id, user_id, agent_id)
        ]
        by_id = {str(event.event_id): event for event in scoped_events}
        source_events = [
            by_id[str(event_id)] for event_id in event_ids
            if str(event_id) in by_id
        ]

        if not source_events:
            return []

        # 2. 为每个源事件获取上下文
        event_details: List[SourceEventDetail] = []

        for event in source_events:
            # A neighboring message is context only within the same session.
            before_events: List[RawEvent] = []
            after_events: List[RawEvent] = []
            if context_window > 0 and event.session_id is not None:
                # 获取前 N 条消息
                before_stmt = (
                    select(RawEvent)
                    .where(
                        and_(
                            RawEvent.tenant_id == event.tenant_id,
                            RawEvent.user_id == event.user_id,
                            RawEvent.agent_id == event.agent_id,
                            RawEvent.session_id == event.session_id,
                            or_(
                                RawEvent.created_at < event.created_at,
                                and_(
                                    RawEvent.created_at == event.created_at,
                                    RawEvent.id < event.id,
                                ),
                            ),
                        )
                    )
                    .order_by(RawEvent.created_at.desc(), RawEvent.id.desc())
                    .limit(context_window)
                )
                before_result = await session.execute(before_stmt)
                before_events = list(before_result.scalars().all())
                before_events.reverse()  # 反转顺序，使其从旧到新

                # 获取后 N 条消息
                after_stmt = (
                    select(RawEvent)
                    .where(
                        and_(
                            RawEvent.tenant_id == event.tenant_id,
                            RawEvent.user_id == event.user_id,
                            RawEvent.agent_id == event.agent_id,
                            RawEvent.session_id == event.session_id,
                            or_(
                                RawEvent.created_at > event.created_at,
                                and_(
                                    RawEvent.created_at == event.created_at,
                                    RawEvent.id > event.id,
                                ),
                            ),
                        )
                    )
                    .order_by(RawEvent.created_at.asc(), RawEvent.id.asc())
                    .limit(context_window)
                )
                after_result = await session.execute(after_stmt)
                after_events = list(after_result.scalars().all())

            # 构建上下文
            context = []
            for ctx_event in before_events + after_events:
                context.append({
                    "event_id": str(ctx_event.event_id),
                    "event_type": ctx_event.event_type,
                    "content": ctx_event.content,
                    "created_at": ctx_event.created_at.isoformat(),
                })

            # 构建详细信息
            detail = SourceEventDetail(
                event_id=str(event.event_id),
                event_type=event.event_type,
                content=event.content,
                context=context if context else None,
                created_at=event.created_at,
                metadata=event.event_metadata,
            )
            event_details.append(detail)

        logger.info(
            f"Retrieved {len(event_details)} source events with context "
            f"(window={context_window})"
        )

        return event_details

    def get_source_events_with_context(
        self,
        event_ids: List[UUID],
        context_window: int = 2,
    ) -> List[SourceEventDetail]:
        """获取源事件及其上下文 (同步)

        Args:
            event_ids: 源事件 ID 列表
            context_window: 上下文窗口大小 (前后各取 N 条消息), 默认 2

        Returns:
            List[SourceEventDetail]: 源事件详细信息列表
        """
        if not event_ids:
            return []

        session = self.session  # type: ignore

        # 1. 查询源事件本身
        stmt = select(RawEvent).where(RawEvent.event_id.in_(event_ids))
        result = session.execute(stmt)
        source_events = list(result.scalars().all())

        if not source_events:
            return []

        # 2. 为每个源事件获取上下文
        event_details: List[SourceEventDetail] = []

        for event in source_events:
            # 获取前 N 条消息
            before_stmt = (
                select(RawEvent)
                .where(
                    and_(
                        RawEvent.tenant_id == event.tenant_id,
                        RawEvent.user_id == event.user_id,
                        RawEvent.agent_id
                        == (event.agent_id),
                        or_(
                            RawEvent.created_at < event.created_at,
                            and_(
                                RawEvent.created_at == event.created_at,
                                RawEvent.id < event.id,
                            ),
                        ),
                    )
                )
                .order_by(RawEvent.created_at.desc(), RawEvent.id.desc())
                .limit(context_window)
            )
            before_result = session.execute(before_stmt)
            before_events = list(before_result.scalars().all())
            before_events.reverse()

            # 获取后 N 条消息
            after_stmt = (
                select(RawEvent)
                .where(
                    and_(
                        RawEvent.tenant_id == event.tenant_id,
                        RawEvent.user_id == event.user_id,
                        RawEvent.agent_id
                        == (event.agent_id),
                        or_(
                            RawEvent.created_at > event.created_at,
                            and_(
                                RawEvent.created_at == event.created_at,
                                RawEvent.id > event.id,
                            ),
                        ),
                    )
                )
                .order_by(RawEvent.created_at.asc(), RawEvent.id.asc())
                .limit(context_window)
            )
            after_result = session.execute(after_stmt)
            after_events = list(after_result.scalars().all())

            # 构建上下文
            context = []
            for ctx_event in before_events + after_events:
                context.append({
                    "event_id": str(ctx_event.event_id),
                    "event_type": ctx_event.event_type,
                    "content": ctx_event.content,
                    "created_at": ctx_event.created_at.isoformat(),
                })

            # 构建详细信息
            detail = SourceEventDetail(
                event_id=str(event.event_id),
                event_type=event.event_type,
                content=event.content,
                context=context if context else None,
                created_at=event.created_at,
                metadata=event.event_metadata,
            )
            event_details.append(detail)

        logger.info(
            f"Retrieved {len(event_details)} source events with context "
            f"(window={context_window})"
        )

        return event_details

    async def batch_get_source_events_async(
        self,
        event_ids_list: List[List[UUID]],
        tenant_id: str,
        user_id: str,
        agent_id: str,
    ) -> Dict[str, SourceEventDetail]:
        """批量获取源事件 (异步, 优化性能)

        Args:
            event_ids_list: 多个记忆的源事件 ID 列表的列表
            tenant_id: 租户 ID; 与 user_id/agent_id 一起限定读取范围
            user_id: 用户 ID
            agent_id: 代理 ID

        Returns:
            Dict[str, SourceEventDetail]: event_id -> 源事件详情的映射

        L0 原文按 tenant/user/agent 隔离, 与 attach_source_events_async 一致;
        调用方传入的 event_id 不会绕过该范围。
        """
        # 展平所有事件 ID
        all_event_ids = []
        for event_ids in event_ids_list:
            all_event_ids.extend(event_ids)

        # 去重
        unique_event_ids = list(set(all_event_ids))

        if not unique_event_ids:
            return {}

        session = self.session  # type: ignore

        # 批量查询所有事件
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(unique_event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        result = await session.execute(stmt)
        events = list(result.scalars().all())

        # 构建映射
        event_map: Dict[str, SourceEventDetail] = {}
        for event in events:
            detail = SourceEventDetail(
                event_id=str(event.event_id),
                event_type=event.event_type,
                content=event.content,
                context=None,  # 批量查询不包含上下文
                created_at=event.created_at,
                metadata=event.event_metadata,
            )
            event_map[str(event.event_id)] = detail

        logger.info(f"Batch retrieved {len(event_map)} source events")

        return event_map

    def batch_get_source_events(
        self,
        event_ids_list: List[List[UUID]],
        tenant_id: str,
        user_id: str,
        agent_id: str,
    ) -> Dict[str, SourceEventDetail]:
        """批量获取源事件 (同步, 优化性能)

        Args:
            event_ids_list: 多个记忆的源事件 ID 列表的列表
            tenant_id: 租户 ID; 与 user_id/agent_id 一起限定读取范围
            user_id: 用户 ID
            agent_id: 代理 ID

        Returns:
            Dict[str, SourceEventDetail]: event_id -> 源事件详情的映射

        L0 原文按 tenant/user/agent 隔离, 与 attach_source_events 一致;
        调用方传入的 event_id 不会绕过该范围。
        """
        # 展平所有事件 ID
        all_event_ids = []
        for event_ids in event_ids_list:
            all_event_ids.extend(event_ids)

        # 去重
        unique_event_ids = list(set(all_event_ids))

        if not unique_event_ids:
            return {}

        session = self.session  # type: ignore

        # 批量查询所有事件
        stmt = select(RawEvent).where(
            RawEvent.event_id.in_(unique_event_ids),
            RawEvent.tenant_id == tenant_id,
            RawEvent.user_id == user_id,
            RawEvent.agent_id == agent_id,
        )
        result = session.execute(stmt)
        events = list(result.scalars().all())

        # 构建映射
        event_map: Dict[str, SourceEventDetail] = {}
        for event in events:
            detail = SourceEventDetail(
                event_id=str(event.event_id),
                event_type=event.event_type,
                content=event.content,
                context=None,  # 批量查询不包含上下文
                created_at=event.created_at,
                metadata=event.event_metadata,
            )
            event_map[str(event.event_id)] = detail

        logger.info(f"Batch retrieved {len(event_map)} source events")

        return event_map

    async def trace_full_conflict_chain_async(
        self,
        memory: StructuredMemory,
        direction: Literal["forward", "backward", "both"] = "both",
    ) -> List[ConflictChainNode]:
        """追溯完整冲突链路 (异步)

        Args:
            memory: 结构化记忆
            direction: 追溯方向
                - forward: 这条记忆后来被什么替代了
                - backward: 这条记忆替代了什么
                - both: 完整链路

        Returns:
            List[ConflictChainNode]: 冲突链节点列表 (按时间顺序)
        """
        session = self.session  # type: ignore
        nodes: List[ConflictChainNode] = []

        # 向后追溯 (找到所有被当前记忆替代的旧记忆)
        if direction in ("backward", "both"):
            current = memory
            while current.supersedes_id is not None:
                stmt = select(StructuredMemory).where(
                    StructuredMemory.id == current.supersedes_id
                )
                result = await session.execute(stmt)
                old_memory = result.scalar_one_or_none()

                if old_memory:
                    node = ConflictChainNode(
                        memory_id=str(old_memory.memory_id),
                        content=old_memory.content,
                        memory_type=old_memory.memory_type,
                        confidence=old_memory.confidence,
                        valid_from=old_memory.valid_from,
                        valid_to=old_memory.valid_to,
                        supersedes_id=old_memory.supersedes_id,
                        superseded_by_id=old_memory.superseded_by_id,
                        created_at=old_memory.created_at,
                    )
                    nodes.insert(0, node)  # 插入到链路头部
                    current = old_memory
                else:
                    break

        # 添加当前记忆节点
        current_node = ConflictChainNode(
            memory_id=str(memory.memory_id),
            content=memory.content,
            memory_type=memory.memory_type,
            confidence=memory.confidence,
            valid_from=memory.valid_from,
            valid_to=memory.valid_to,
            supersedes_id=memory.supersedes_id,
            superseded_by_id=memory.superseded_by_id,
            created_at=memory.created_at,
        )
        nodes.append(current_node)

        # 向前追溯 (找到所有替代当前记忆的新记忆)
        if direction in ("forward", "both"):
            current = memory
            while current.superseded_by_id is not None:
                stmt = select(StructuredMemory).where(
                    StructuredMemory.id == current.superseded_by_id
                )
                result = await session.execute(stmt)
                new_memory = result.scalar_one_or_none()

                if new_memory:
                    node = ConflictChainNode(
                        memory_id=str(new_memory.memory_id),
                        content=new_memory.content,
                        memory_type=new_memory.memory_type,
                        confidence=new_memory.confidence,
                        valid_from=new_memory.valid_from,
                        valid_to=new_memory.valid_to,
                        supersedes_id=new_memory.supersedes_id,
                        superseded_by_id=new_memory.superseded_by_id,
                        created_at=new_memory.created_at,
                    )
                    nodes.append(node)  # 添加到链路尾部
                    current = new_memory
                else:
                    break

        logger.debug(
            f"Traced full conflict chain for memory {memory.memory_id}: "
            f"{len(nodes)} nodes (direction={direction})"
        )

        return nodes

    def trace_full_conflict_chain(
        self,
        memory: StructuredMemory,
        direction: Literal["forward", "backward", "both"] = "both",
    ) -> List[ConflictChainNode]:
        """追溯完整冲突链路 (同步)

        Args:
            memory: 结构化记忆
            direction: 追溯方向

        Returns:
            List[ConflictChainNode]: 冲突链节点列表 (按时间顺序)
        """
        session = self.session  # type: ignore
        nodes: List[ConflictChainNode] = []

        # 向后追溯
        if direction in ("backward", "both"):
            current = memory
            while current.supersedes_id is not None:
                stmt = select(StructuredMemory).where(
                    StructuredMemory.id == current.supersedes_id
                )
                result = session.execute(stmt)
                old_memory = result.scalar_one_or_none()

                if old_memory:
                    node = ConflictChainNode(
                        memory_id=str(old_memory.memory_id),
                        content=old_memory.content,
                        memory_type=old_memory.memory_type,
                        confidence=old_memory.confidence,
                        valid_from=old_memory.valid_from,
                        valid_to=old_memory.valid_to,
                        supersedes_id=old_memory.supersedes_id,
                        superseded_by_id=old_memory.superseded_by_id,
                        created_at=old_memory.created_at,
                    )
                    nodes.insert(0, node)
                    current = old_memory
                else:
                    break

        # 添加当前记忆节点
        current_node = ConflictChainNode(
            memory_id=str(memory.memory_id),
            content=memory.content,
            memory_type=memory.memory_type,
            confidence=memory.confidence,
            valid_from=memory.valid_from,
            valid_to=memory.valid_to,
            supersedes_id=memory.supersedes_id,
            superseded_by_id=memory.superseded_by_id,
            created_at=memory.created_at,
        )
        nodes.append(current_node)

        # 向前追溯
        if direction in ("forward", "both"):
            current = memory
            while current.superseded_by_id is not None:
                stmt = select(StructuredMemory).where(
                    StructuredMemory.id == current.superseded_by_id
                )
                result = session.execute(stmt)
                new_memory = result.scalar_one_or_none()

                if new_memory:
                    node = ConflictChainNode(
                        memory_id=str(new_memory.memory_id),
                        content=new_memory.content,
                        memory_type=new_memory.memory_type,
                        confidence=new_memory.confidence,
                        valid_from=new_memory.valid_from,
                        valid_to=new_memory.valid_to,
                        supersedes_id=new_memory.supersedes_id,
                        superseded_by_id=new_memory.superseded_by_id,
                        created_at=new_memory.created_at,
                    )
                    nodes.append(node)
                    current = new_memory
                else:
                    break

        logger.debug(
            f"Traced full conflict chain for memory {memory.memory_id}: "
            f"{len(nodes)} nodes (direction={direction})"
        )

        return nodes
