"""Keyword candidates must be ranked before the database result window closes."""

from datetime import UTC, datetime, timedelta

import pytest

from mnemos.core.retrieval.retrievers.keyword import KeywordRetriever
from mnemos.storage.models import StructuredMemory


def _memories():
    now = datetime.now(UTC)
    target = StructuredMemory(
        tenant_id="rank-test", user_id="owner", agent_id="default",
        memory_type="fact", content="蓝桥项目的负责人是林溪。",
        source_event_ids=[], confidence=0.9,
        created_at=now - timedelta(days=100),
    )
    newer_partial_matches = [
        StructuredMemory(
            tenant_id="rank-test", user_id="owner", agent_id="default",
            memory_type="fact", content=f"其他项目的负责人是成员{i}。",
            source_event_ids=[], confidence=0.9,
            created_at=now - timedelta(minutes=i),
        )
        for i in range(60)
    ]
    other_user = StructuredMemory(
        tenant_id="rank-test", user_id="other", agent_id="default",
        memory_type="fact", content="蓝桥项目的负责人是另一人。",
        source_event_ids=[], confidence=0.9, created_at=now,
    )
    return target, [target, *newer_partial_matches, other_user]


def test_sync_keyword_recall_ranks_all_matches_before_limit(db_session):
    target, memories = _memories()
    db_session.add_all(memories)
    db_session.flush()

    results = KeywordRetriever(db_session).retrieve(
        query="蓝桥项目的负责人是谁？", tenant_id="rank-test", user_id="owner",
        limit=10, terms=["蓝桥", "负责人"],
    )

    assert len(results) == 10
    assert results[0] == (target, 1.0)
    assert all(score == 0.5 for _, score in results[1:])


@pytest.mark.asyncio
async def test_async_keyword_recall_ranks_all_matches_before_limit(async_db_session):
    target, memories = _memories()
    async_db_session.add_all(memories)
    await async_db_session.flush()

    results = await KeywordRetriever(async_db_session).retrieve_async(
        query="蓝桥项目的负责人是谁？", tenant_id="rank-test", user_id="owner",
        limit=10, terms=["蓝桥", "负责人"],
    )

    assert len(results) == 10
    assert results[0] == (target, 1.0)
    assert all(score == 0.5 for _, score in results[1:])
