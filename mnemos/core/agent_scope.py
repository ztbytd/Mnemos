"""Validation helpers for agent-scoped memory."""

import re


DEFAULT_AGENT_ID = "default"
_AGENT_ID_RE = re.compile(r"^[^\s:]{1,128}$")


def validate_agent_id(value: str) -> str:
    """Return a canonical, bounded agent identifier."""
    normalized = value.strip()
    if not _AGENT_ID_RE.fullmatch(normalized):
        raise ValueError("agent_id 必须是 1-128 位且不能包含空白、冒号或换行")
    return normalized
