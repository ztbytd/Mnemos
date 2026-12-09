"""One answer-evidence allowance for retrieval and non-retrieval baselines."""

import json
from typing import Callable, TypeVar

from mnemos.config.settings import settings
from mnemos.core.chat.service import ChatService, chat_evidence_budget
from mnemos.utils.token_budget import build_text_token_counter

T = TypeVar("T")


def history_evidence(history: list[dict[str, str]]) -> str:
    """Count exactly the delivered history roles, source dates and content."""
    messages = ChatService._build_messages("", "", history)[1:-1]
    return json.dumps(messages, ensure_ascii=False) if messages else ""


class AnswerEvidenceBudget:
    def __init__(self, question: str):
        self.limit = chat_evidence_budget(question, None)
        self.counter = build_text_token_counter(
            model=settings.model_provider("chat")[0], method=settings.chat_token_counter,
            tokenizer_path=settings.chat_tokenizer_path,
            tokenizer_model=settings.chat_tokenizer_model,
        )

    def fit_items(
        self, items: list[T], render: Callable[[list[T]], str], *, keep_latest: bool = False,
    ) -> tuple[list[T], dict]:
        """Keep whole ranked results or a chronological suffix; never cut facts."""
        retained = list(items)
        original = self.counter.count(render(retained)).tokens
        while retained and self.counter.count(render(retained)).tokens > self.limit:
            retained.pop(0 if keep_latest else -1)
        diagnostic = self.record(render(retained))
        diagnostic.update(
            original_tokens=original, original_items=len(items), delivered_items=len(retained),
            truncated=len(retained) != len(items),
            truncation_policy="oldest_whole_message" if keep_latest else "lowest_ranked_whole_result",
        )
        return retained, diagnostic

    def record(self, evidence: str) -> dict:
        count = self.counter.count(evidence)
        if count.tokens > self.limit:
            raise ValueError("Delivered answer evidence exceeds the shared evaluation budget")
        return {
            "protocol": "shared-evidence-v2", "configured_limit": settings.token_budget,
            "effective_limit": self.limit, "delivered_tokens": count.tokens,
            "count_method": count.method, "exact_request_count": count.exact_request_count,
        }

    def check_context(self, prompt: str, question: str, history: list | None) -> dict:
        messages = ChatService._build_messages(prompt, question, history)
        count = self.counter.count(json.dumps(messages, ensure_ascii=False))
        available = (
            settings.chat_context_window_tokens - settings.chat_response_reserve_tokens
            if settings.chat_context_window_tokens is not None else None
        )
        if available is not None and count.tokens > available:
            raise ValueError("Answer prompt plus response reserve exceeds configured model context")
        return {"input_tokens_estimate": count.tokens, "available_input_tokens": available,
                "response_reserve_tokens": settings.chat_response_reserve_tokens}
