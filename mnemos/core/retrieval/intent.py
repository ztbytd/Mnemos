"""Model-based query intent classification with an explicit UNKNOWN fallback."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any

from openai import AsyncOpenAI, OpenAI

from mnemos.config.settings import settings
from mnemos.utils.model_usage import record_model_usage
from mnemos.utils.openai_compat import get_openai_default_headers

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    CHAT = "chat"
    TASK = "task"
    REVIEW = "review"
    HISTORY = "history"
    UNKNOWN = "unknown"


class TemporalFocus(str, Enum):
    CURRENT = "current"
    PAST = "past"
    FUTURE = "future"
    BOTH = "both"
    UNKNOWN = "unknown"


class MemoryNeed(StrEnum):
    NONE = "none"
    PERSONAL = "personal"
    PROBE = "probe"


@dataclass(frozen=True)
class QueryInterpretation:
    intent: QueryIntent
    confidence: float
    temporal_focus: TemporalFocus
    lookup_clues: tuple[str, ...] = ()
    answer_target: str | None = None
    include_historical_evidence: bool = False
    entity_clues: tuple[str, ...] = ()
    memory_need: MemoryNeed | None = None
    classification_status: str = "model"
    classification_reason: str | None = None
    classification_error_type: str | None = None
    classification_response: str | None = None


_INTENT_PROMPT = """Interpret the user's query for memory retrieval. Return JSON only:
{"intent":"chat|task|review|history|unknown","confidence":0.0,"temporal_focus":"current|past|future|both|unknown","lookup_clues":[],"answer_target":null,"include_historical_evidence":false,"entity_clues":[],"memory_need":"none|personal|probe"}.

Memory need is independent of the operation's intent:
- none: greetings, acknowledgments, statements without a question, explicit general knowledge/advice, or editing/creative requests that do not ask for a prior user fact. Do not look up private facts for an explicitly general question.
- personal: answering requires a prior user fact, preference, event or state not fully supplied in the current query.
- probe: a concrete fact/relation is asked, but without context it could refer to the user's records or to general advice. This includes elliptical questions about where an item is kept or what a person starts with when revising. Preserve the concrete answer_target and lookup_clues for a bounded evidence check, even if the operation is chat. Do not classify a greeting or a bare continuation as probe. Multiple matching entities require clarification, not guessing.
The absence of “我” does not establish that a fact question is general. A question does not assert its own answer; “给了我几包” supplies no numeric quantity.
answer_target and lookup_clues describe ONLY a fact that may require the user's
records. For none, both must be empty: editing targets, social messages and
explicitly general advice are not memory lookup targets. If a concrete situational
fact could be either a remembered choice or advice, use probe and preserve the
original requested relation rather than rewriting it into hypothetical advice.

Intent (classify the requested operation, not isolated keywords):
- chat: conversation, general advice, or content editing without a personalized choice or user fact to retrieve. Missing text or an attachment does not change a clear editing request into unknown when its target is explicitly named (e.g., "这段话", "这个文件"); ask for the missing content in the reply. Editing remains chat when a continuation explicitly names its target. A bare continuation command without a named target is not chat.
- task: retrieve a personal fact or act/choose using the user's facts, preferences, events, or ongoing constraints, including those stated in this query. One past event is task unless a former version or state is sought. A supplied old condition used for a current decision also remains task.
- review: verify or correct an identifiable claim or inspect its record/source. A topic or proposition suffices; exact evidence need not already be known. If a fact question explicitly asks to check whether a stored record is wrong, prioritize review over task.
- history: retrieve a former state or plan, an old version, or a change to a continuing fact, name, or plan. Asking only for the new value of a changed attribute is still history. If the old version merely identifies an entity before a different attribute is asked, use task.
- unknown: without context, the required object or operation cannot be identified. A bare continuation command with no named target and no personal fact, preference, event, or verification clue is unknown; this rule takes priority over chat's content-editing rule. Verification wording with only an unspecified pointer is unknown. A clear topic and relation can still be task/history even if several matching memories need clarification. A social acknowledgment without a request is chat.

Temporal focus (independent of intent): Identify the fact/relation asked for; its value type does not determine time. Use past/current/future only if the query constrains when THAT relation holds or happened; use both only when answering requires former and later states. A change-point question alone takes the time of the change, not both. Otherwise use unknown.
- Time in a clause that merely identifies an entity/source does not transfer to a different attribute. An object's brand, model, name or physical specification is normally unknown even if the user owns it or selected it at a dated event. In contrast, ask which object the user currently uses/owns -> current. A current contact relation or explicitly ongoing preference also has current focus.
- A dated event's action, timing, and participants take the event's focus. A provider or venue booked for a dated appointment is a participant; its separate phone number is not.
- A personal recommendation constrained by an ongoing preference, device, or circumstance has current focus. A hypothetical estimate using an old measurement has unknown focus. Aggregated habitual frequency is unknown without a time window; aggregation of explicitly dated records takes that window's focus.
- Grammatical tense, a typical future deadline, stored data, or a past action mentioned only as background do not establish focus. Chat without a memory fact and review asking only for provenance/correctness have unknown focus, including requests for the first or latest message mentioning a claim: message order does not make the claimed fact past. This field is a retrieval hint, never a command to discard evidence.

Historical evidence: true only when a formerly valid or superseded state/version must be retrieved to answer or identify the entity: former state/plan, comparison with a later state, or a replaced/cancelled version used as an identifying bridge. The answer may itself be current. False for an isolated past action, an unrevised plan/expectation, an old measurement used only as input, a claim being verified or its source/original wording, or an old condition already fully supplied for a current decision.

lookup_clues: short names or meaningful relations in the query for finding evidence; never invent a missing name. answer_target: the fact requested. entity_clues: only distinctive names/values explicitly given that identify an entity before another attribute is answered; exclude generic topics, roles, ordinary locations, and relative dates. Use [] if none.

Contrast examples (illustrate meanings, not fixed text templates):
- "把这段话润色一下。" (text absent) -> chat, unknown time; target named, ask for text.
- "再调一点。" (no context) -> unknown, unknown time; no named target or personal clue.
- "把这封邮件再写得简洁些。" (text absent) -> chat, unknown time; continuation names its target.
- "我睡觉怕光，帮我选卧室窗帘。" -> task, current time; "遮光窗帘有哪些种类？" -> chat, unknown time.
- "这个说法对吗？" (no context or identifiable claim) -> unknown; "核对‘我已换工作’这条记忆。" -> review, unknown time, historical_evidence=false.
- "原计划在柳溪馆、后来改址的会议，主持人是谁？" -> task, unknown time, historical_evidence=true; "计划在柳溪馆开的会议，主持人是谁？" -> task, unknown time, historical_evidence=false.
- "上周预约的是哪家修理店？" -> task, past time; "上周预约的修理店电话是多少？" -> task, unknown time.
- "下月要参观哪场展览？" -> task, future time; "下月要参观的展览策展人是谁？" -> task, unknown time.
- "我家的投影仪是什么型号？" -> task, unknown time; "我现在用的是哪台投影仪？" -> task, current time.
- "周日给狗洗澡预约的是哪家店？" -> task, future time; "周日预约的宠物店电话是多少？" -> task, unknown time.
- "什么时候停用旧门禁卡？" -> history, past time, historical_evidence=true; "旧卡与新卡权限如何变化？" -> history, both, historical_evidence=true.
"""


class IntentClassifier:
    """Use the configured model; route uncertain or failed calls conservatively."""

    def __init__(
        self, client: OpenAI | None = None, async_client: AsyncOpenAI | None = None
    ) -> None:
        if settings.intent_base_url and not settings.intent_api_key:
            logger.warning("INTENT_BASE_URL is pending INTENT_API_KEY; using general provider")
        self.model, base_url, api_key = settings.model_provider("intent")
        if client is not None or async_client is not None:
            self.client = client
            self.async_client = async_client
        elif api_key:
            options = dict(
                api_key=api_key,
                base_url=base_url,
                timeout=settings.llm_timeout,
                max_retries=settings.llm_max_retries,
                default_headers=get_openai_default_headers(),
            )
            self.client = OpenAI(**options)
            self.async_client = AsyncOpenAI(**options)
        else:
            self.client = None
            self.async_client = None

    @staticmethod
    def _parse_detailed(response: Any) -> QueryInterpretation:
        usage = getattr(response, "usage", None)
        record_model_usage(
            kind="intent",
            prompt_tokens=getattr(usage, "prompt_tokens", 0),
            completion_tokens=getattr(usage, "completion_tokens", 0),
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty intent response")
        data = json.loads(content)
        if not isinstance(data, dict) or not {"intent", "confidence"} <= data.keys():
            raise ValueError("Missing intent decision fields")
        intent = QueryIntent(data["intent"])
        confidence = data["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Invalid intent confidence")
        try:
            focus = TemporalFocus(data.get("temporal_focus", "unknown"))
        except ValueError:
            focus = TemporalFocus.UNKNOWN
        raw_clues = data.get("lookup_clues", [])
        clues = (
            tuple(dict.fromkeys(clue.strip() for clue in raw_clues[:8] if isinstance(clue, str) and clue.strip()))
            if isinstance(raw_clues, list) else ()
        )
        raw_target = data.get("answer_target")
        target = raw_target.strip() if isinstance(raw_target, str) and raw_target.strip() else None
        include_historical = data.get("include_historical_evidence") is True
        raw_entity_clues = data.get("entity_clues", [])
        entity_clues = (
            tuple(dict.fromkeys(
                clue.strip() for clue in raw_entity_clues[:4]
                if isinstance(clue, str) and clue.strip()
            ))
            if isinstance(raw_entity_clues, list) else ()
        )
        fallback_need = (
            MemoryNeed.PERSONAL
            if intent in {QueryIntent.TASK, QueryIntent.REVIEW, QueryIntent.HISTORY}
            else MemoryNeed.PROBE if target and clues else MemoryNeed.NONE
        )
        memory_need = MemoryNeed(data.get("memory_need", fallback_need.value))
        # Resolve inconsistent model fields, without interpreting any query words.
        # An explicitly declared memory lookup cannot simultaneously veto lookup.
        if memory_need == MemoryNeed.NONE and target and clues:
            memory_need = MemoryNeed.PROBE
        if memory_need == MemoryNeed.NONE and (
            focus != TemporalFocus.UNKNOWN or include_historical
        ):
            # Time/version hints describe a requested memory relation by this
            # contract. A simultaneous lookup veto is internally inconsistent;
            # let the existing bounded fallback check the query as supplied.
            raise ValueError("No-memory decision conflicts with a fact-time/version requirement")
        if memory_need == MemoryNeed.PROBE and not (target and clues):
            raise ValueError("Probe decision lacks its fact target or lookup clues")
        return QueryInterpretation(
            intent=intent,
            confidence=float(confidence) if intent != QueryIntent.UNKNOWN else 0.0,
            temporal_focus=focus,
            lookup_clues=clues,
            answer_target=target,
            include_historical_evidence=include_historical,
            entity_clues=entity_clues,
            memory_need=memory_need,
            classification_response=content,
        )

    @classmethod
    def _parse(cls, response: Any) -> tuple[QueryIntent, float]:
        interpretation = cls._parse_detailed(response)
        return interpretation.intent, interpretation.confidence

    @classmethod
    def _fallback_interpretation(
        cls, query: str, reason: str, *, error_type: str | None = None,
        response_content: str | None = None,
    ) -> QueryInterpretation:
        """The interpretation used when the model cannot be consulted.

        UNKNOWN intent routes to the default strategy, which retrieves no memory
        at all. Letting a provider failure or an invalid response fall through to
        that strategy silently converts any non-empty question into a refusal, so
        the fallback is a bounded probe instead: the query is its own lookup clue
        and the evidence check still runs. An empty query stays a no-op, and a
        failed classification is logged distinctly from an empty one.
        """
        if not query.strip():
            return QueryInterpretation(
                QueryIntent.UNKNOWN, 0.0, TemporalFocus.UNKNOWN,
                classification_status="skipped", classification_reason="empty_query",
            )
        logger.warning(
            "Intent classification unavailable (%s); probing evidence instead", reason
        )
        return QueryInterpretation(
            QueryIntent.CHAT,
            0.0,
            TemporalFocus.UNKNOWN,
            lookup_clues=(query.strip(),),
            answer_target=query.strip(),
            memory_need=MemoryNeed.PROBE,
            include_historical_evidence=True,
            classification_status="fallback", classification_reason=reason,
            classification_error_type=error_type, classification_response=response_content,
        )

    @classmethod
    def _interpret_response(cls, response: Any, query: str) -> QueryInterpretation:
        try:
            return cls._parse_detailed(response)
        except Exception as exc:
            choices = getattr(response, "choices", None)
            content = getattr(getattr(choices[0], "message", None), "content", None) if choices else None
            return cls._fallback_interpretation(
                query, "invalid_response", error_type=type(exc).__name__,
                response_content=content if isinstance(content, str) else None,
            )

    def classify_detailed(self, query: str) -> QueryInterpretation:
        if not query.strip() or self.client is None:
            return self._fallback_interpretation(query, "no_client")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _INTENT_PROMPT},
                    {"role": "user", "content": query},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            return self._fallback_interpretation(query, "provider_error", error_type=type(exc).__name__)
        return self._interpret_response(response, query)

    async def classify_detailed_async(self, query: str) -> QueryInterpretation:
        if not query.strip() or self.async_client is None:
            return self._fallback_interpretation(query, "no_client")
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _INTENT_PROMPT},
                    {"role": "user", "content": query},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            return self._fallback_interpretation(query, "provider_error", error_type=type(exc).__name__)
        return self._interpret_response(response, query)

    def classify(self, query: str) -> tuple[QueryIntent, float]:
        result = self.classify_detailed(query)
        return result.intent, result.confidence

    async def classify_async(self, query: str) -> tuple[QueryIntent, float]:
        result = await self.classify_detailed_async(query)
        return result.intent, result.confidence

    def classify_batch(self, queries: list[str]) -> list[tuple[QueryIntent, float]]:
        return [self.classify(query) for query in queries]
