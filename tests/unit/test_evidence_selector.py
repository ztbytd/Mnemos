"""Focused checks for model-selected recall evidence."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mnemos.core.retrieval.evidence_selector import EvidenceSelector
from mnemos.core.retrieval.intent import TemporalFocus


def _memory(memory_id: int, content: str):
    return SimpleNamespace(id=memory_id, content=content, source_event_ids=[])


def _response(
    answer_ids: list[int],
    bridge_ids: list[int] | None = None,
    partial_ids: list[int] | None = None,
    contradiction_ids: list[int] | None = None,
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "answer_ids": answer_ids, "bridge_ids": bridge_ids or [],
            "partial_ids": partial_ids or [],
            "contradiction_ids": contradiction_ids or [],
            "requirements": [{"need": "requested fact", "answer_ids": answer_ids,
                              "bridge_ids": bridge_ids or []}] if answer_ids else [],
        })))],
        usage=None,
    )


def test_selector_keeps_only_model_chosen_answer_evidence():
    create = Mock(return_value=_response([1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "The pet's name is Poppy"), 0.6),
              (_memory(2, "The balcony curtains are blue"), 0.2)]

    selected, status = selector.select(
        "What is the pet's name?", "pet name", TemporalFocus.UNKNOWN, ranked, set()
    )

    assert status == "selected"
    assert selected == ranked[:1]
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    assert [item["id"] for item in payload["candidates"]] == [1, 2]
    assert payload["question"] == "What is the pet's name?"


def test_review_selector_receives_original_source_content():
    create = Mock(return_value=_response([1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "The owner is Lu"), 0.8)]
    source = {
        "event_id": "event-11", "event_type": "message",
        "content": {"role": "user", "text": "The owner changed from Jiang to Lu"},
    }
    ranked[0][0].source_event_ids = [source["event_id"]]
    payload = json.loads(create.return_value.choices[0].message.content)
    payload["support_checks"] = [{"memory_id": 1, "verdict": "supported", "identity": "direct",
                                  "bridge_ids": [], "evidence_quotes": [{"memory_id": 1,
                                  "event_id": source["event_id"], "quote": source["content"]["text"]}]}]
    create.return_value.choices[0].message.content = json.dumps(payload)

    selected, status = selector.select(
        "Find the original message saying Jiang changed to Lu",
        "original message", TemporalFocus.UNKNOWN, ranked, set(),
        source_events_by_candidate={1: [source]},
    )

    assert status == "selected"
    assert selected == ranked
    payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
    shown = payload["candidates"][0]["source_events"][0]
    assert shown["content"] == source["content"]
    assert shown["source_refs"] == ["E1"]
    assert "event_id" not in shown
    assert selector.last_diagnostic["source_handles"]["E1"]["event_id"] == source["event_id"]


def test_selector_can_abstain_when_no_candidate_supports_answer():
    create = Mock(return_value=_response([]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")

    selected, status = selector.select(
        "What is the name?", None, TemporalFocus.UNKNOWN,
        [(_memory(1, "Unrelated fact"), 0.5)], set(),
    )

    assert status == "selected"
    assert selected == []


@pytest.mark.parametrize("question, evidence", [
    ("Did I name the hamster Poppy?", "My hamster is named Poppy."),
    ("Did I paint the gate blue?", "The gate is blue."),
    ("Did the appointment happen on Friday?", "An appointment was planned for Friday."),
])
def test_selector_can_return_partial_evidence_without_claiming_full_support(
    question, evidence,
):
    create = Mock(return_value=_response([], partial_ids=[1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, evidence), 0.7), (_memory(2, "Unrelated"), 0.6)]

    selected, status = selector.select(
        question, None, TemporalFocus.UNKNOWN, ranked, set(),
    )

    assert status == "partial"
    assert selected == ranked[:1]
    assert "partial_ids" in create.call_args.kwargs["messages"][0]["content"]


def test_program_preserves_all_model_selected_roles():
    create = Mock(return_value=_response([2], partial_ids=[1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "The gate is blue"), 0.8),
              (_memory(2, "I painted the gate blue"), 0.7)]

    selected, status = selector.select(
        "Did I paint the gate blue?", None, TemporalFocus.PAST, ranked, set(),
    )

    assert status == "selected"
    assert selected == [ranked[1], ranked[0]]
    assert selector.last_selection_roles == {2: "answer", 1: "partial"}


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_ids", [[1], []])
async def test_mixed_evidence_preserves_each_role_and_its_original(answer_ids):
    ranked = [(_memory(i, f"original {i}"), .9) for i in range(1, 5)]
    for m, _ in ranked: m.source_event_ids = [f"event-{m.id}"]
    sources = {m.id: [{"event_id": f"event-{m.id}", "content": {"text": m.content}}] for m, _ in ranked}
    response = _response(answer_ids, [4], [2], [3])
    data = json.loads(response.choices[0].message.content)
    data["support_checks"] = [{"memory_id": i, "verdict": role, "identity": "context", "bridge_ids": [4],
        "evidence_quotes": [{"memory_id": j, "event_id": f"event-{j}", "quote": f"original {j}"} for j in [i, 4]]}
        for i, role in [*([(1, "supported")] if answer_ids else []), (2, "partial"), (3, "contradicted")]]
    response.choices[0].message.content = json.dumps(data)
    create = AsyncMock(return_value=response)
    selector = EvidenceSelector(async_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    selected, status = await selector.select_async("Multiple requested facts", None, TemporalFocus.UNKNOWN,
        ranked, {4}, source_events_by_candidate=sources)
    assert [m.id for m, _ in selected] == [*answer_ids, 2, 3, 4]
    assert status == ("selected" if answer_ids else "contradicted")
    assert selector.last_selection_roles[2] == "partial" and selector.last_selection_roles[3] == "contradiction"
    assert set(selector.last_source_quotes) == {*answer_ids, 2, 3, 4}
    assert create.await_count == 1


@pytest.mark.parametrize("bad", [[], None, {"answer_ids": [1, 1], "bridge_ids": []}])
def test_invalid_envelope_or_duplicate_ids_get_bounded_correction(bad):
    rejected = SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(bad)))])
    create = Mock(side_effect=[rejected, _response([1])])
    selector = EvidenceSelector(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    ranked = [(_memory(1, "fact"), .9)]
    assert selector.select("question", None, TemporalFocus.UNKNOWN, ranked, set()) == (ranked, "selected")
    assert create.call_count == 2


def test_partial_selection_rejects_unknown_ids():
    create = Mock(return_value=_response([], partial_ids=[999]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "A fact"), 0.5)]

    selected, status = selector.select(
        "Question", None, TemporalFocus.UNKNOWN, ranked, set(),
    )

    assert status == "failed"
    assert selected == ranked


def test_explicit_contradiction_has_its_own_status():
    create = Mock(return_value=_response([], contradiction_ids=[1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "I did not paint the gate; my neighbor did."), 0.8)]

    selected, status = selector.select(
        "Did I paint the gate?", None, TemporalFocus.PAST, ranked, set(),
    )

    assert status == "contradicted"
    assert selected == ranked


def test_selector_preserves_entity_bridge_when_answer_is_selected():
    create = Mock(return_value=_response([2], [1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    bridge = _memory(1, "The project was scheduled for one city")
    answer = _memory(2, "The project owner is Rowan")

    selected, status = selector.select(
        "Who owns the project?", "owner", TemporalFocus.CURRENT,
        [(bridge, 0.8), (answer, 0.4)], {1},
    )

    assert status == "selected"
    assert [memory.id for memory, _ in selected] == [2, 1]


def test_selector_does_not_auto_attach_a_same_name_bridge():
    create = Mock(return_value=_response([3]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    bridge_a = SimpleNamespace(id=1, content="Code A", structured_data={"subject": "A"})
    bridge_b = SimpleNamespace(id=2, content="Code B", structured_data={"subject": "B"})
    answer_a = SimpleNamespace(id=3, content="Owner of A", structured_data={"subject": "A"})

    selected, status = selector.select(
        "Who owns A?", "owner", TemporalFocus.UNKNOWN,
        [(bridge_a, 0.9), (bridge_b, 0.8), (answer_a, 0.7)], {1, 2},
    )

    assert status == "selected"
    assert [memory.id for memory, _ in selected] == [3]


def test_invalid_model_ids_leave_candidates_available():
    create = Mock(return_value=_response([999]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "A fact"), 0.5)]

    selected, status = selector.select(
        "Question", None, TemporalFocus.UNKNOWN, ranked, set()
    )

    assert status == "failed"
    assert selected == ranked


def test_entity_bridge_without_answer_does_not_pass_selection():
    create = Mock(return_value=_response([], [1]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(1, "Project code is ZX-14"), 0.7)]

    selected, status = selector.select(
        "When does ZX-14 launch?", "launch date", TemporalFocus.FUTURE,
        ranked, {1},
    )

    assert status == "selected"
    assert selected == []


@pytest.mark.asyncio
async def test_async_selector_uses_same_selection_contract():
    create = AsyncMock(return_value=_response([2]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(async_client=client, model="test-model")
    ranked = [(_memory(1, "Unrelated"), 0.7), (_memory(2, "Answer"), 0.4)]

    selected, status = await selector.select_async(
        "Question", "answer", TemporalFocus.UNKNOWN, ranked, set()
    )

    assert status == "selected"
    assert selected == ranked[1:]
    create.assert_awaited_once()


def test_selector_sends_no_candidates_when_pool_exceeds_limit():
    create = Mock()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    selector = EvidenceSelector(client=client, model="test-model")
    ranked = [(_memory(number, "Fact"), 0.5) for number in range(11)]

    selected, status = selector.select(
        "Question", None, TemporalFocus.UNKNOWN, ranked, set()
    )

    assert status == "skipped"
    assert selected == ranked
    create.assert_not_called()
