"""Deterministic, provider-independent evaluation matching."""

import re
from typing import Any, List, Optional, Tuple


def normalize_for_match(text: str) -> str:
    """Normalize wording without changing semantic tokens."""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def answer_keyword_score(
    answer: str,
    expected_keywords: Optional[List[str]],
) -> Optional[float]:
    """Return the fraction of required answer facts present."""
    if not expected_keywords:
        return None
    normalized_answer = normalize_for_match(answer)
    hits = sum(
        1
        for keyword in expected_keywords
        if normalize_for_match(keyword) in normalized_answer
    )
    return hits / len(expected_keywords)


def score_retrieval(
    expected_keyword_groups: List[List[str]],
    recalled_contents: List[str],
) -> Tuple[int, int, int]:
    """Return TP, FP and FN using one-to-one maximum matching."""
    normalized_recalled = list(
        dict.fromkeys(normalize_for_match(item) for item in recalled_contents)
    )
    normalized_groups = [
        [normalize_for_match(keyword) for keyword in group]
        for group in expected_keyword_groups
    ]

    candidates = [
        [
            recalled_index
            for recalled_index, content in enumerate(normalized_recalled)
            if all(keyword in content for keyword in group)
        ]
        for group in normalized_groups
    ]
    recalled_to_expected: dict[int, int] = {}

    def assign(expected_index: int, seen: set[int]) -> bool:
        for recalled_index in candidates[expected_index]:
            if recalled_index in seen:
                continue
            seen.add(recalled_index)
            previous = recalled_to_expected.get(recalled_index)
            if previous is None or assign(previous, seen):
                recalled_to_expected[recalled_index] = expected_index
                return True
        return False

    matches = sum(
        1
        for expected_index in range(len(normalized_groups))
        if assign(expected_index, set())
    )
    return (
        matches,
        len(normalized_recalled) - matches,
        len(normalized_groups) - matches,
    )


def count_superseded_recalled(
    query_metadata: Optional[dict[str, Any]],
    recalled_contents: List[str],
) -> int:
    """Count results containing dataset-annotated superseded facts."""
    if not query_metadata:
        return 0
    raw = query_metadata.get("superseded_keywords")
    if raw is None:
        raw = query_metadata.get("superseded_keyword")
    if isinstance(raw, str):
        keywords = [raw]
    elif isinstance(raw, list):
        keywords = [item for item in raw if isinstance(item, str)]
    else:
        keywords = []
    normalized_keywords = [normalize_for_match(item) for item in keywords if item]
    return sum(
        1
        for content in recalled_contents
        if any(keyword in normalize_for_match(content) for keyword in normalized_keywords)
    )
