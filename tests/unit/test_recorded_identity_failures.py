"""Replay the actual four v5 selector outputs against their original sources."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from mnemos.core.retrieval.evidence_selector import EvidenceSelector


FIXTURE = json.loads((Path(__file__).parents[2] / "evaluation/regressions/evidence_identity_v5.json")
                     .read_text(encoding="utf8"))
CASES = [(case, raw) for case in FIXTURE["cases"] for raw in case["recorded_responses"]]


@pytest.mark.parametrize("case,raw", CASES)
def test_recorded_own_originals_do_not_require_an_external_bridge(case, raw):
    selector = EvidenceSelector(client=NS())
    selector._source_handles.entries = case["source_handles"]
    ranked = [(NS(**row), .9) for row in case["memory_records"]]
    sources = {int(mid): rows for mid, rows in case["sources"].items()}
    response = NS(choices=[NS(message=NS(content=raw))], usage=None)
    selected, status = selector._checked_selection(
        response, ranked, set(), sources, set(), False,
        reconsidered=True, query=case["question"],
    )
    assert status == "selected" and selected
    assert all(len(events) == 2 for events in selector.last_source_quotes.values())
    assert all(not req["bridge_ids"] for req in selector.last_requirement_coverage)

