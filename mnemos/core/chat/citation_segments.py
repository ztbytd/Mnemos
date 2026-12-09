"""Stable answer segments for source attribution.

Segments retain offsets into the exact model reply. A period inside quoted L0
text is part of the same segment as its closing quote and citation marker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


_REFERENCE = r"(?:M:\d+|L0:[0-9a-fA-F-]{36})"
CITATION_MARKER = re.compile(
    rf"【{_REFERENCE}(?:\s*[,，、;；]\s*{_REFERENCE})*】"
)
CITATION_LIKE_MARKER = re.compile(r"【(?=[^】]*(?:M|L0)\s*:)[^】]*】")
_OPEN_QUOTES = {"“": "”", "‘": "’", "「": "」", "『": "』"}
_CLOSE_QUOTES = set(_OPEN_QUOTES.values())
_SENTENCE_END = set("。！？!?；;")


@dataclass(frozen=True)
class AnswerSegment:
    text: str
    start: int
    end: int
    kind: str  # claim, heading, or question

    @property
    def requires_citation(self) -> bool:
        return self.kind == "claim"


def _kind(text: str) -> str:
    stripped = text.strip()
    if re.fullmatch(r"#{1,6}\s+.+", stripped):
        return "heading"
    if re.fullmatch(r"\*\*[^*]+\*\*", stripped):
        return "heading"
    # A short line introducing a list or section is presentation structure.
    if len(stripped) <= 80 and stripped.endswith(("：", ":")) and not CITATION_LIKE_MARKER.search(stripped):
        return "heading"
    if stripped.endswith(("？", "?")) and not CITATION_LIKE_MARKER.search(stripped):
        return "question"
    return "claim"


def answer_segments(reply: str) -> list[AnswerSegment]:
    """Split readable answer spans without detaching quotes or citations."""
    output: list[AnswerSegment] = []

    def add(start: int, end: int) -> None:
        while start < end and reply[start].isspace():
            start += 1
        while end > start and reply[end - 1].isspace():
            end -= 1
        if start < end:
            text = reply[start:end]
            output.append(AnswerSegment(text, start, end, _kind(text)))

    line_start = 0
    for line in reply.splitlines(keepends=True):
        content_end = line_start + len(line.rstrip("\r\n"))
        start = line_start
        quote_stack: list[str] = []
        in_backticks = False
        index = line_start
        while index < content_end:
            marker = CITATION_LIKE_MARKER.match(reply, index)
            if marker is not None:
                index = marker.end()
                continue
            char = reply[index]
            if char == "`":
                in_backticks = not in_backticks
            elif not in_backticks:
                if char in _OPEN_QUOTES:
                    quote_stack.append(_OPEN_QUOTES[char])
                elif quote_stack and char == quote_stack[-1]:
                    quote_stack.pop()
                elif char == '"':
                    if quote_stack and quote_stack[-1] == '"':
                        quote_stack.pop()
                    else:
                        quote_stack.append('"')
                elif char in _SENTENCE_END and not quote_stack:
                    end = index + 1
                    while end < content_end and reply[end] in _CLOSE_QUOTES:
                        end += 1
                    while end < content_end:
                        marker_start = end
                        while marker_start < content_end and reply[marker_start] in " \t":
                            marker_start += 1
                        marker = CITATION_LIKE_MARKER.match(reply, marker_start)
                        if marker is None:
                            break
                        end = marker.end()
                    add(start, end)
                    start = end
                    index = end - 1
            index += 1
        add(start, content_end)
        line_start += len(line)
    return output
