"""Program-enforced review invariants, independent of model semantic judgments."""
import pytest

from mnemos.core.chat.service import ChatService
from tests.unit.test_review_contract_correction import review_case, valid_review


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing_scope", "uncertain_scope", "missing_element", "partial", "uncertain", "unsupported"])
async def test_complete_cannot_override_unverified_or_inconsistent_review(monkeypatch, fault):
    review = valid_review()
    if fault == "missing_scope": review.pop("answer_scope")
    elif fault == "uncertain_scope": review["answer_scope"]["status"] = "uncertain"
    elif fault == "missing_element": review["coverage"]["missing_elements"] = ["requested date is unknown"]
    else: review["claim_checks"][0]["verdict"] = fault
    service, memory, calls = review_case(monkeypatch, [review])
    original = "设备验收通过【M:7】。"
    answer, _, _ = await service._repair_missing_citations(original, [memory], question="设备验收结果？")
    assert answer == original and len(calls) == 1
    assert service.citation_repair_diagnostic["model_coverage_status"] == "complete"
    assert service.citation_repair_diagnostic["coverage_status"] == "uncertain"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["direct_fact", "scope_inference"])
@pytest.mark.parametrize("cited", [False, True])
@pytest.mark.parametrize("fault", ["missing_quotes", "wrong_event", "unlinked_event", "fabricated_text"])
async def test_unverified_support_never_authorizes_citation_or_supported_label(monkeypatch, kind, cited, fault):
    review = valid_review()
    check = review["claim_checks"][0]
    check["kind"] = kind
    if fault == "missing_quotes": check["evidence_quotes"] = []
    elif fault == "wrong_event": check["evidence_quotes"][0]["event_id"] = "other-event"
    elif fault == "fabricated_text": check["evidence_quotes"][0]["quote"] = "a fabricated original"
    service, memory, calls = review_case(monkeypatch, [review])
    if fault == "unlinked_event": memory.source_ref.event_ids = []
    original = "设备验收通过" + ("【M:7】" if cited else "") + "。"
    answer, _, applied = await service._repair_missing_citations(original, [memory], question="设备验收结果？")
    assert answer == original and not applied and len(calls) == 1
    diag = service.citation_repair_diagnostic
    assert diag["claim_review"][0]["verdict"] == "uncertain"
    assert diag["claim_review"][0]["model_verdict"] == "supported"
    assert diag["binding_errors"]
    assert diag["coverage_status"] == "uncertain"


@pytest.mark.asyncio
async def test_already_cited_current_input_requires_real_user_quote(monkeypatch):
    review = valid_review()
    review["claim_checks"] = [{"index": 0, "kind": "current_input", "verdict": "current_input",
                               "memory_ids": [], "source_quote": "设备验收通过"}]
    service, memory, calls = review_case(monkeypatch, [review])
    answer, _, _ = await service._repair_missing_citations("设备验收通过【M:7】。", [memory], question="设备验收了吗？")
    assert answer == "设备验收通过【M:7】。" and len(calls) == 1
    assert service.citation_repair_diagnostic["binding_errors"][0]["reason"] == "current_input_requires_exact_user_quote"


@pytest.mark.parametrize("kind,verdict,ids", [
    ("nonfactual", "supported", []), ("current_input", "supported", []),
    ("unsupported", "supported", []), ("nonfactual", "nonfactual", [7]),
    ("direct_fact", "current_input", []), ("scope_inference", "nonfactual", []),
    ("direct_fact", "supported", [7, 7]),
])
def test_contradictory_fields_and_duplicate_ids_are_contract_errors(kind, verdict, ids):
    review = valid_review()
    review["claim_checks"] = [{"index": 0, "kind": kind, "verdict": verdict, "memory_ids": ids}]
    assert ChatService._citation_review_contract_errors(review, missing_count=0, claim_count=1,
                                                       valid_ids={7}, needs_coverage=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["【M:记忆整数ID】", "【M:99999】", "【M:7】【M:unknown】"])
async def test_invalid_pointer_replaced_only_from_verified_review(monkeypatch, marker):
    service, memory, calls = review_case(monkeypatch, [valid_review()])
    original = f"设备验收通过。{marker}"
    answer, _, applied = await service._repair_missing_citations(original, [memory], question="验收结果？")
    assert answer == "设备验收通过。【M:7】" and applied and len(calls) == 1
    diag = service.citation_repair_diagnostic
    assert diag["before_invalid"] == 1 and diag["after_invalid"] == 0
    assert diag["before_invalid_replacement_answer"] == original
    assert diag["replaced_invalid_segments"] == [0]
    assert diag["coverage_status"] == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["no_quote", "hidden_quote", "partial", "unsupported"])
async def test_invalid_pointer_without_verified_support_is_preserved_and_not_passed(monkeypatch, fault):
    review = valid_review()
    if fault == "no_quote":
        review["claim_checks"][0]["evidence_quotes"] = []
    elif fault in {"partial", "unsupported"}:
        review["claim_checks"][0]["verdict"] = fault
    service, memory, calls = review_case(monkeypatch, [review])
    if fault == "hidden_quote":
        service.last_visible_l0_sources = {}
    original = "设备验收通过。【M:记忆整数ID】"
    answer, _, applied = await service._repair_missing_citations(original, [memory], question="验收结果？")
    assert answer == original and not applied and len(calls) == 1
    assert service.citation_repair_diagnostic["after_invalid"] == 1
    assert service.citation_repair_diagnostic["coverage_status"] == "uncertain"


@pytest.mark.asyncio
async def test_invalid_and_missing_pointers_share_one_review_with_stable_offsets(monkeypatch):
    review = valid_review()
    review["claim_checks"].append({**review["claim_checks"][0], "index": 1})
    service, memory, calls = review_case(monkeypatch, [review])
    answer, _, applied = await service._repair_missing_citations(
        "验收结果是通过【M:记忆整数ID】。验收结果是通过。", [memory], question="验收结果？")
    assert answer == "验收结果是通过【M:7】。验收结果是通过【M:7】。" and applied and len(calls) == 1
    assert service.citation_repair_diagnostic["after_missing"] == 0
    assert service.citation_repair_diagnostic["after_invalid"] == 0
