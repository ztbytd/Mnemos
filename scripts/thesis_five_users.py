"""Deterministic user subset; preserve every selected original event and query."""

from __future__ import annotations

import copy
import hashlib
from collections import Counter

SELECTION_SALT = "mnemos-thesis-five-users-v1"
DATASET_NAME = "mnemos-thesis-dialogues-five-users-v1"
PARENT_SHA256 = "B1A4022F30FD936B70F07E84A1136E30D0421C9D5058ACD05D91995D4718EB0D"
SCENARIOS = {"simple_recall", "multi_hop", "temporal", "conflict", "update", "abstention"}


def build_subset(original: dict) -> dict:
    users = sorted({q["user_id"] for q in original["queries"]})
    if len(users) != 10:
        raise ValueError("Expected the frozen ten-user parent dataset")
    ranked = sorted(users, key=lambda user: (
        hashlib.sha256(f"{SELECTION_SALT}:{user}".encode()).hexdigest(), user,
    ))
    selected = sorted(ranked[:5])
    selected_set = set(selected)
    events = [copy.deepcopy(e) for e in original["write_events"] if e["user_id"] in selected_set]
    queries = [copy.deepcopy(q) for q in original["queries"] if q["user_id"] in selected_set]
    for user in selected:
        if Counter(q["scenario"] for q in queries if q["user_id"] == user) != Counter({s: 1 for s in SCENARIOS}):
            raise ValueError("Each selected user must retain all six original scenarios")
        if sum(e["user_id"] == user for e in events) != 12:
            raise ValueError("Each selected user must retain all twelve original events")
    metadata = copy.deepcopy(original.get("metadata") or {})
    metadata.update({
        "formal": False, "frozen": True, "total_users": 5, "total_events": 60,
        "total_queries": 30, "scenario_counts": dict(sorted(Counter(q["scenario"] for q in queries).items())),
        "parent_dataset": "mnemos-thesis-dialogues-v1", "parent_dataset_sha256": PARENT_SHA256,
        "evaluation_protocol": "five-users-v1-user-concurrency5-v1",
        "subset_selection": {"method": "sha256 salt:user_id, ascending digest, first five",
                             "salt": SELECTION_SALT, "selected_user_ids": selected,
                             "uses_model_results": False},
    })
    return {"name": DATASET_NAME, "version": "1.0",
            "description": "原冻结十用户数据集的固定五用户子集；每用户六类原题，保留完整历史。",
            "write_events": events, "queries": queries, "metadata": metadata}
