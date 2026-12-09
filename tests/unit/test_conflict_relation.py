"""A version change requires an explicit target, independent of wording."""

from unittest.mock import Mock

import pytest

from mnemos.core.ingestion.conflict import ConflictDetector, MemoryRelation
from mnemos.storage.models import StructuredMemory


def _memory(index: int, content: str, *, agent_id: str = "frontend-chat") -> StructuredMemory:
    return StructuredMemory(
        id=index, tenant_id="tenant-a", user_id="user-a", agent_id=agent_id,
        memory_type="fact", content=content, source_event_ids=[], confidence=0.9,
    )


def test_wording_and_structured_attribute_cannot_invalidate_without_target() -> None:
    old = _memory(1, "我目前在阳台种的是薄荷。")
    old.structured_data = {"attribute": "balcony_plant", "value": "薄荷"}
    new = _memory(2, "我现在阳台种的是迷迭香。")
    new.structured_data = {"attribute": "current_plant", "value": "迷迭香"}
    detector = ConflictDetector(object(), embedding_service=Mock())
    assert detector.classify_relation(old, new) == MemoryRelation.RELATED
    assert detector.detect_conflicts(
        new, "tenant-a", "user-a", existing_memories=[old]
    ) == []
    assert detector.detect_conflicts(
        new, "tenant-a", "user-a", target_memory_id=1,
        existing_memories=[old], new_embedding=[0.0, 1.0],
        existing_embeddings={1: [1.0, 0.0]},
    ) == [old]


def test_additive_fact_is_kept_when_no_target_is_given() -> None:
    old = _memory(1, "我种薄荷")
    new = _memory(2, "我还种迷迭香")
    assert ConflictDetector.classify_relation(old, new) == MemoryRelation.RELATED


@pytest.mark.parametrize("invalid", ["other-agent", "other-user", "expired", "missing"])
def test_invalid_target_fails_closed(invalid: str) -> None:
    old = _memory(1, "旧事实")
    if invalid == "other-agent":
        old.agent_id = "other-agent"
    elif invalid == "other-user":
        old.user_id = "other-user"
    elif invalid == "expired":
        from datetime import datetime
        old.valid_to = datetime.utcnow()
    new = _memory(2, "新事实")
    detector = ConflictDetector(object(), embedding_service=Mock())
    with pytest.raises(ValueError):
        detector.detect_conflicts(
            new, "tenant-a", "user-a", target_memory_id=1,
            existing_memories=[] if invalid == "missing" else [old],
        )


def test_identical_content_does_not_prove_semantic_duplication() -> None:
    old = _memory(1, "我喜欢咖啡")
    new = _memory(2, "我喜欢咖啡")
    assert ConflictDetector.classify_relation(old, new) == MemoryRelation.RELATED


def test_only_same_scoped_record_is_a_mechanical_duplicate() -> None:
    old = _memory(1, "原记录")
    same = _memory(1, "摘要措辞改变")
    assert ConflictDetector.classify_relation(old, same) == MemoryRelation.DUPLICATE
    same.agent_id = "other-agent"
    assert ConflictDetector.classify_relation(old, same) == MemoryRelation.RELATED
