"""Structural provenance checks accept language variation and reject bad evidence."""

from datetime import timedelta
from uuid import uuid4

import pytest

from mnemos.core.ingestion.extractor import ExtractedMemory
from mnemos.core.references import PROVENANCE_KEY, provenance, seal_decision, validate_decision
from tests.semantic_fixtures import NOW, decision, event, memory


@pytest.mark.parametrize(
    "raw,summary,data",
    [
        ("新跑鞋已经试过了，尺码合适。", "用户新跑鞋尺码合适", {"subject": "用户的新跑鞋"}),
        ("这次儿童场先讲陶器。", "儿童场讲解先从陶器开始", {"subject": "儿童场讲解"}),
        ("这几盆迷迭香周末浇一次。", "这些香草周末浇水", {"subject": "这几盆迷迭香"}),
        ("The new trainers fit well.", "My new running shoes fit.", {"object": "running shoes"}),
        (
            "新しい靴はサイズが合っています。",
            "新しいランニングシューズは適切なサイズです。",
            {"object": "シューズ"},
        ),
    ],
)
def test_direct_semantic_decision_does_not_require_identical_names(raw, summary, data):
    source = event(raw)
    old_source = event("旧跑鞋用于训练。", when=NOW - timedelta(days=1))
    unrelated = memory(2, "旧跑鞋", old_source, structured_data={"subject": "旧跑鞋"})
    item = ExtractedMemory(memory_type="fact", content=summary, structured_data=data)
    seal_decision(item, decision(source), source.event_id)
    validate_decision(item, source, [unrelated], [old_source])


@pytest.mark.parametrize(
    "old_data",
    [
        {"subject": "小圆桌", "attribute": "主菜", "value": "番茄炖牛腩"},
        {"subject": "小圆桌的主菜", "value": "番茄炖牛腩"},
        {"subject": "用户", "object": "小圆桌主菜番茄炖牛腩"},
    ],
)
def test_composed_relation_uses_actual_premise_not_contiguous_label(old_data):
    original = event("小圆桌的主菜准备做番茄炖牛腩。", when=NOW - timedelta(days=1))
    old = memory(1, "主菜关系", original, structured_data=old_data)
    source = event("牛腩不要放辣椒，改放黑胡椒。")
    item = ExtractedMemory(
        memory_type="fact", content="小圆桌主菜番茄炖牛腩改放黑胡椒。", context_memory_ids=[1]
    )
    seal_decision(
        item, decision(source, identity="context", premises=[(old, original)]), source.event_id
    )
    validate_decision(item, source, [old], [original])


@pytest.mark.parametrize(
    "fault",
    [
        "missing_proof",
        "changed_fact",
        "changed_dependency",
        "wrong_event",
        "missing_source",
        "made_up_quote",
        "wrong_memory",
        "foreign_source",
        "foreign_memory",
        "future_source",
        "missing_time",
        "unreviewed_time",
    ],
)
def test_invalid_provenance_is_rejected(fault):
    old_source = event("炖锅的锅盖裂了，还未买新的。", when=NOW - timedelta(days=1))
    old = memory(1, "尚未买新的炖锅锅盖", old_source)
    source = event("新锅盖买到了，尺寸合适。")
    item = ExtractedMemory(
        memory_type="fact", content="炖锅的新锅盖买到了。", context_memory_ids=[1]
    )
    proof = decision(source, identity="context", premises=[(old, old_source)])
    if fault == "made_up_quote":
        proof.evidence[-1].quote = "不存在的原话"
    if fault == "wrong_memory":
        proof.evidence[-1].memory_id = 999
    if fault == "unreviewed_time":
        proof.time_supported = False
    seal_decision(item, proof, source.event_id)
    originals = [old_source]
    if fault == "missing_proof":
        item.structured_data = None
    if fault == "changed_fact":
        item.content += "，已经使用。"
    if fault == "changed_dependency":
        item.context_memory_ids = []
    if fault == "wrong_event":
        item.structured_data[PROVENANCE_KEY]["source_event_id"] = str(uuid4())
    if fault == "missing_source":
        originals = []
    if fault == "foreign_source":
        old_source.user_id = "someone_else"
    if fault == "foreign_memory":
        old.user_id = "someone_else"
    if fault == "future_source":
        old_source.created_at = NOW + timedelta(days=1)
    if fault == "missing_time":
        old_source.created_at = None
    with pytest.raises(ValueError):
        validate_decision(item, source, [old], originals)


@pytest.mark.parametrize("operation", ["replace", "retract"])
def test_replacement_needs_reviewed_target_original(operation):
    original = event("手册还在校对。", when=NOW - timedelta(days=1))
    old = memory(1, "手册还在校对", original)
    source = event("手册校对完成了。")
    item = ExtractedMemory(
        memory_type="fact", content="手册校对完成", operation=operation, target_memory_id=1
    )
    seal_decision(item, decision(source), source.event_id)
    with pytest.raises(ValueError):
        validate_decision(item, source, [old], [original])
    seal_decision(item, decision(source, target=(old, original)), source.event_id)
    validate_decision(item, source, [old], [original])


def test_legacy_memory_does_not_gain_a_fabricated_identity_decision():
    source = event("它放好了。")
    old = memory(1, "它放好了", source)
    assert provenance(old) is None
