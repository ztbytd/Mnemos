"""Configurable text-token counters for evidence budgeting.

This module deliberately knows no model names.  A deployment chooses a
counter and binds a local tokenizer to the configured answer model.  Counts
of text alone are never represented as exact API request counts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenCount:
    tokens: int
    method: str
    exact_request_count: bool = False


class TextTokenCounter(Protocol):
    def count(self, text: str) -> TokenCount: ...


_COUNTER_FACTORIES: dict[str, Callable[[str, str], TextTokenCounter]] = {}


def register_text_token_counter(
    method: str, factory: Callable[[str, str], TextTokenCounter],
) -> None:
    """Allow a provider package to add a counter without editing retrieval."""
    if method in {"conservative", "tiktoken", "tokenizer_json"}:
        raise ValueError("Built-in token counter names cannot be replaced")
    _COUNTER_FACTORIES[method] = factory


class ConservativeCounter:
    """Safe-ish fallback for text; request framing remains uncounted."""

    def count(self, text: str) -> TokenCount:
        # A UTF-8 byte budget is deliberately more cautious than chars / 4.
        # It is still an estimate, not a provider guarantee.
        return TokenCount(len(text.encode("utf-8")), "utf8_estimate")


class TiktokenCounter:
    """Use the configured model's encoding; never assume a GPT alias."""

    def __init__(self, model: str) -> None:
        import tiktoken

        self.encoding = tiktoken.encoding_for_model(model)

    def count(self, text: str) -> TokenCount:
        return TokenCount(len(self.encoding.encode(text)), "tiktoken_text")


class JsonTokenizerCounter:
    """Load any Hugging Face tokenizer.json supplied by the deployment."""

    def __init__(self, path: str) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(path)))

    def count(self, text: str) -> TokenCount:
        return TokenCount(len(self.tokenizer.encode(text, add_special_tokens=False).ids),
                          "tokenizer_json_text")


def build_text_token_counter(
    *, model: str, method: str, tokenizer_path: str = "",
    tokenizer_model: str = "",
) -> TextTokenCounter:
    """Select a text counter by configuration, not model-name branches.

    A tokenizer file must be pinned to the exact configured model, or the
    conservative fallback is used.  Unknown/failed backends are visible in
    logs rather than silently receiving an unrelated encoding.
    """
    if method == "tiktoken":
        try:
            return TiktokenCounter(model)
        except (ImportError, KeyError, ValueError) as exc:
            logger.warning("Token counter unavailable for model %s: %s", model, exc)
    elif method == "tokenizer_json":
        if tokenizer_path and tokenizer_model == model:
            try:
                return JsonTokenizerCounter(tokenizer_path)
            except (ImportError, OSError, ValueError) as exc:
                logger.warning("Configured tokenizer unavailable: %s", exc)
        else:
            logger.warning("Tokenizer path and exact model binding required; using estimate")
    elif method in _COUNTER_FACTORIES:
        try:
            return _COUNTER_FACTORIES[method](model, tokenizer_path)
        except (ImportError, OSError, ValueError) as exc:
            logger.warning("Registered token counter %s unavailable: %s", method, exc)
    elif method != "conservative":
        logger.warning("Unknown token counter method %s; using estimate", method)
    return ConservativeCounter()
