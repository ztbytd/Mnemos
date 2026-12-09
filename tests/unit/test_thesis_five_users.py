"""Fixed-subset provenance and review gates; no provider requests."""

import copy
import hashlib
import json
from collections import Counter

import pytest

from evaluation.datasets.loader import DatasetLoader
from scripts import run_thesis_reduced as reduced
from scripts.thesis_five_users import build_subset


def dataset():
    return json.loads(reduced.FIVE_USER_DATASET.read_text(encoding="utf-8"))


def review_fixture():
    raw = dataset()
    queries = raw["queries"]
    rows = [{"query_id": q["query_id"], "answer": "saved answer", "success": True} for q in queries]
    cases = {q["query_id"]: {
        "answer_sha256": hashlib.sha256(b"saved answer").hexdigest(),
        "answer_correct": True, "correct_source": None if q["expected_abstention"] else True,
        "stale_fact_used": False, "unsupported_detail": False,
        "needs_adjudication": False, "reason": "Review bound to the saved answer and its visible sources.",
    } for q in queries}
    data = {"profile": "five-users", "dataset": reduced.FIVE_USER_DATASET.stem,
            "runs": {"full": {"status": "completed", "run_id": "five-run", "result_sha256": "digest"}}}
    review = {"run_id": "five-run", "result_sha256": "digest", "reviewer": "Codex",
              "review_type": "ai_precheck", "cases": cases}
    payload = {"dataset": data["dataset"], "result": {"query_results": rows}}
    return data, review, payload, queries


def test_subset_is_the_exact_deterministic_parent_slice_with_complete_history():
    parent = json.loads(reduced.formal.DATASET.read_text(encoding="utf-8"))
    before = copy.deepcopy(parent)
    subset = dataset()
    assert build_subset(parent) == subset and parent == before
    users = set(subset["metadata"]["subset_selection"]["selected_user_ids"])
    assert len(users) == 5
    assert subset["write_events"] == [e for e in parent["write_events"] if e["user_id"] in users]
    assert subset["queries"] == [q for q in parent["queries"] if q["user_id"] in users]
    assert Counter(q["scenario"] for q in subset["queries"]) == Counter({s: 5 for s in {
        "simple_recall", "multi_hop", "temporal", "conflict", "update", "abstention",
    }})
    assert len(subset["write_events"]) == 60 and len(subset["queries"]) == 30
    loaded = DatasetLoader.load_from_json(reduced.FIVE_USER_DATASET)
    assert len(loaded.write_events) == 60 and len(loaded.queries) == 30
    shuffled = {**parent, "queries": list(reversed(parent["queries"]))}
    assert build_subset(shuffled)["metadata"]["subset_selection"] == subset["metadata"]["subset_selection"]


def test_subset_provenance_and_frozen_parent_hash_are_preserved():
    assert reduced.formal.sha256(reduced.formal.DATASET) == reduced.formal.EXPECTED_HASHES["dataset_sha256"]
    assert dataset()["metadata"]["parent_dataset_sha256"] == reduced.formal.sha256(reduced.formal.DATASET)
    assert reduced.formal.sha256(reduced.FIVE_USER_DATASET) == reduced.FIVE_USER_DATASET_SHA256
    for profile, expected in [("ten-users", 60), ("five-users", 30)]:
        assert reduced.evaluation_profile(profile)["queries_per_mode"] == expected


def test_modified_subset_is_rejected_before_any_run(tmp_path, monkeypatch):
    modified = dataset()
    modified["queries"][0]["query_text"] = "changed question"
    path = tmp_path / reduced.FIVE_USER_DATASET.name
    path.write_text(json.dumps(modified), encoding="utf-8")
    monkeypatch.setattr(reduced, "FIVE_USER_DATASET", path)
    with pytest.raises(RuntimeError, match="Frozen"):
        reduced.evaluation_profile("five-users")


def test_complete_thirty_case_review_reports_scaled_denominators():
    gate = reduced.validate_full_review(*review_fixture())
    assert gate["passed"] is True
    assert gate["denominators"] == {"answer_correct": 30, "correct_abstention": 5,
                                    "correct_source": 25, "stale_fact_used": 10}
    assert gate["thresholds"] == {"answer_correct": 24, "correct_abstention": 4,
                                  "correct_source": 23, "stale_fact_used": 1}
    assert gate["independent_human_review_completed"] is False


@pytest.mark.parametrize("metric,scenario,allowed,blocked", [
    ("answer_correct", None, 6, 7),
    ("answer_correct", "abstention", 1, 2),
    ("correct_source", "answerable", 2, 3),
    ("stale_fact_used", "conflict", 1, 2),
])
def test_scaled_threshold_boundaries_block_bad_comparisons(metric, scenario, allowed, blocked):
    for number, passed in [(allowed, True), (blocked, False)]:
        data, review, payload, queries = review_fixture()
        eligible = [q for q in queries if scenario is None
                    or (scenario == "answerable" and not q["expected_abstention"])
                    or q["scenario"] == scenario]
        for q in eligible[:number]:
            review["cases"][q["query_id"]][metric] = metric == "stale_fact_used"
        assert reduced.validate_full_review(data, review, payload, queries)["passed"] is passed


@pytest.mark.parametrize("fault", ["missing", "duplicate", "foreign_user", "blank", "failed",
                                  "different_dataset", "different_query", "different_profile", "unadjudicated"])
def test_partial_or_mixed_subset_reviews_are_rejected(fault):
    data, review, payload, queries = review_fixture()
    rows = payload["result"]["query_results"]
    if fault == "missing":
        del review["cases"][queries[0]["query_id"]]
    elif fault == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif fault == "foreign_user":
        rows[0]["query_id"] = "thesis-u02-simple"
    elif fault == "blank":
        rows[0]["answer"] = " \n\t"
    elif fault == "failed":
        rows[0]["success"] = False
    elif fault == "different_dataset":
        payload["dataset"] = "mnemos-thesis-dialogues-v1"
    elif fault == "different_query":
        queries[0]["as_of"] = "2026-01-01T00:00:00+08:00"
    elif fault == "different_profile":
        data["profile"] = "ten-users"
    else:
        review["cases"][queries[0]["query_id"]]["needs_adjudication"] = True
    with pytest.raises(ValueError):
        reduced.validate_full_review(data, review, payload, queries)


def test_five_user_manifest_captures_scope_and_blocks_profile_switch(tmp_path, monkeypatch):
    profile = reduced.evaluation_profile("five-users")
    scope = {k: v for k, v in profile.items() if k not in {"dataset_path", "plan_path"}}
    runtime = {"evaluation_scope": scope, "source_hashes": {},
               "execution_settings": {"user_concurrency": 5, "scheduling": "per_user"}}
    monkeypatch.setattr(reduced, "eval_fingerprints", lambda: {"existing-run": "unchanged"})
    output = tmp_path / "new-run"
    result = reduced.load_manifest(output, runtime)
    assert result["dataset"] == reduced.FIVE_USER_DATASET.stem
    assert result["planned_queries"] == 180 and result["queries_per_mode"] == 30
    assert result["writes_per_mode"] == 60 and result["selected_user_ids"] == profile["user_ids"]
    assert result["original_eval_fingerprints"] == {"existing-run": "unchanged"}
    assert reduced.load_manifest(output, runtime) == result
    changed = {**runtime, "evaluation_scope": {**scope, "name": "ten-users"}}
    with pytest.raises(RuntimeError, match="new output directory"):
        reduced.load_manifest(output, changed)


def test_five_user_submission_uses_subset_and_retains_concurrency_five(tmp_path, monkeypatch):
    calls = []
    def api(method, path, payload=None):
        if method == "GET":
            return []
        calls.append(payload)
        return {"run_id": "new-five-run", "status": "completed"}
    monkeypatch.setattr(reduced.formal, "api", api)
    monkeypatch.setattr(reduced.formal, "save_manifest", lambda *_: None)
    def collect(_output, data, mode):
        data["runs"][mode]["result_file"] = "saved-five-result.json"
        return True
    monkeypatch.setattr(reduced, "collect", collect)
    data = {"dataset": reduced.FIVE_USER_DATASET.stem, "runs": {}}
    reduced.run_mode(tmp_path, data, "full")
    assert calls == [{"dataset": reduced.FIVE_USER_DATASET.stem, "mode": "full",
                      "wait_after_write": 0.1, "user_concurrency": 5}]
