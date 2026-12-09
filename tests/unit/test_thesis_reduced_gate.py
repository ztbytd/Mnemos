"""A reduced run must use complete semantic reviews bound to its raw answers."""

import hashlib

import pytest

from scripts.run_thesis_reduced import validate_full_review


def fixture():
    queries, rows, cases = [], [], {}
    scenarios = ("simple_recall", "multi_hop", "temporal", "conflict", "update", "abstention")
    for index in range(60):
        qid = f"q{index}"
        scenario = scenarios[index // 10]
        abstention = scenario == "abstention"
        queries.append({"query_id": qid, "scenario": scenario, "expected_abstention": abstention})
        rows.append({"query_id": qid, "answer": "answer", "success": True})
        cases[qid] = {
            "answer_sha256": hashlib.sha256(b"answer").hexdigest(),
            "answer_correct": True, "correct_source": None if abstention else True,
            "stale_fact_used": False, "unsupported_detail": False,
            "needs_adjudication": False, "reason": "Checked source support and time scope.",
        }
    data = {"runs": {"full": {"status": "completed", "run_id": "run", "result_sha256": "digest"}}}
    review = {"run_id": "run", "result_sha256": "digest", "reviewer": "Codex",
              "review_type": "ai_precheck", "cases": cases}
    return data, review, {"result": {"query_results": rows}}, queries


def test_complete_ai_precheck_is_named_without_claiming_human_review():
    gate = validate_full_review(*fixture())
    assert gate["passed"] is True
    assert gate["answer_correct"] == 60
    assert gate["correct_abstention"] == 10
    assert gate["correct_source"] == 50
    assert gate["independent_human_review_completed"] is False


@pytest.mark.parametrize("field,value", [
    ("answer_sha256", "old-answer"), ("needs_adjudication", True),
    ("answer_correct", "yes"), ("reason", ""), ("correct_source", None),
])
def test_invalid_or_incomplete_review_is_rejected(field, value):
    data, review, payload, queries = fixture()
    review["cases"]["q0"][field] = value
    with pytest.raises(ValueError):
        validate_full_review(data, review, payload, queries)


def test_failed_query_cannot_be_hidden_by_a_positive_review():
    data, review, payload, queries = fixture()
    payload["result"]["query_results"][0]["success"] = False
    with pytest.raises(ValueError, match="successful"):
        validate_full_review(data, review, payload, queries)


@pytest.mark.parametrize("field,value", [("run_id", "old-run"), ("result_sha256", "old-result")])
def test_review_from_another_run_is_rejected(field, value):
    data, review, payload, queries = fixture()
    review[field] = value
    with pytest.raises(ValueError, match="match"):
        validate_full_review(data, review, payload, queries)


@pytest.mark.parametrize("metric,ids", [
    ("answer_correct", range(13)), ("correct_source", range(6)),
    ("answer_correct", range(50, 53)), ("stale_fact_used", range(30, 33)),
])
def test_each_quality_threshold_independently_blocks_remaining_modes(metric, ids):
    data, review, payload, queries = fixture()
    for index in ids:
        review["cases"][f"q{index}"][metric] = metric == "stale_fact_used"
    assert validate_full_review(data, review, payload, queries)["passed"] is False
