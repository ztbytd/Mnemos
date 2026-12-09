"""Tests for model-independent recall cache key construction."""

from mnemos.core.retrieval.cache import build_recall_cache_key


def test_cache_key_is_stable_for_equivalent_payloads() -> None:
    first = build_recall_cache_key(
        "tenant-a",
        "user-a",
        {"query": "hello", "top_k": 10, "filters": {"kind": "preference"}},
    )
    second = build_recall_cache_key(
        "tenant-a",
        "user-a",
        {"filters": {"kind": "preference"}, "top_k": 10, "query": "hello"},
    )

    assert first == second


def test_cache_key_isolated_by_scope_and_request() -> None:
    payload = {"query": "hello", "top_k": 10}
    base = build_recall_cache_key("tenant-a", "user-a", payload)

    assert base != build_recall_cache_key("tenant-b", "user-a", payload)
    assert base != build_recall_cache_key("tenant-a", "user-b", payload)
    assert base != build_recall_cache_key(
        "tenant-a", "user-a", {"query": "different", "top_k": 10}
    )


def test_cache_key_does_not_expose_tenant_user_or_query() -> None:
    key = build_recall_cache_key(
        "private-tenant",
        "private-user",
        {"query": "private query content"},
    )

    assert "private-tenant" not in key
    assert "private-user" not in key
    assert "private query content" not in key
