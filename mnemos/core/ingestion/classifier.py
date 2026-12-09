"""Lossless eligibility check before model-based memory extraction.

This gate only checks event provenance and the presence of text. Deciding
whether a user's wording contains a durable fact belongs to the extractor;
word lists at this stage can drop information before it is ever seen.
"""

from typing import Any

from mnemos.storage.models import RawEvent


class ExtractionClassifier:
    """Admit user messages with text and supported non-message events."""

    def should_extract(self, event: RawEvent) -> bool:
        if event.event_type != "message":
            return event.event_type in {"action", "system"}
        if str(event.content.get("role", "user")).lower() != "user":
            return False
        return bool(self._extract_text(event.content))

    @staticmethod
    def _extract_text(content: dict[str, Any]) -> str:
        for field in ("text", "message", "content"):
            if field in content:
                return str(content[field]).strip()
        return ""
