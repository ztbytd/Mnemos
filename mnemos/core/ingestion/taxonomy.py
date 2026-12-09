"""Validate extraction taxonomy without inferring semantics from wording."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

MemoryType = Literal["fact", "preference", "event", "profile", "goal"]
VALID_MEMORY_TYPES = frozenset({"fact", "preference", "event", "profile", "goal"})


def normalize_attribute(value: Any) -> str:
    """Normalize identifier formatting without guessing semantic aliases."""
    return "_".join(str(value).strip().lower().replace("-", " ").split())


def normalize_taxonomy(
    memory_type: str,
    content: str,
    structured_data: Mapping[str, Any] | None,
) -> tuple[MemoryType, dict[str, Any] | None]:
    """Keep the validated model decision and normalize identifier spelling."""
    if memory_type not in VALID_MEMORY_TYPES:
        raise ValueError(f"memory_type 必须是以下之一: {sorted(VALID_MEMORY_TYPES)}")
    data = dict(structured_data) if structured_data is not None else None
    if data is not None and data.get("attribute") is not None:
        data["attribute"] = normalize_attribute(data["attribute"])
    return cast(MemoryType, memory_type), data
