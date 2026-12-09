"""Taxonomy validation must not override model semantics from phrase matches."""

import pytest
from pydantic import ValidationError

from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.ingestion.taxonomy import normalize_attribute


@pytest.mark.parametrize(
    ("memory_type", "content", "attribute"),
    [
        ("fact", "我现在是工程师", "current_state"),
        ("preference", "用户每周六喜欢骑车", "activity"),
        ("event", "用户明天下午开会", "schedule"),
        ("profile", "用户的名字是张三", "full-name"),
    ],
)
def test_model_type_and_attribute_are_not_rewritten_by_content(
    memory_type: str, content: str, attribute: str
) -> None:
    memory = ExtractedMemory(
        memory_type=memory_type, content=content,
        structured_data={"attribute": attribute, "value": "example"},
    )
    assert memory.memory_type == memory_type
    assert memory.structured_data["attribute"] == normalize_attribute(attribute)


def test_only_identifier_format_is_normalized() -> None:
    assert normalize_attribute("Full Name") == "full_name"
    assert normalize_attribute("food-preference") == "food_preference"
    assert normalize_attribute("职业") == "职业"


def test_evidence_fields_are_preserved() -> None:
    data = {"attribute": "balcony_plant", "value": "薄荷", "source_note": "model"}
    memory = ExtractedMemory(memory_type="fact", content="我种薄荷", structured_data=data)
    assert memory.structured_data == data


def test_unknown_memory_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedMemory(memory_type="habit", content="用户每天跑步")
