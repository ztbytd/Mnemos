"""Export an evaluation run to a human review CSV.

Input is the JSON body returned by GET /api/v1/eval/runs/{run_id}, or the
inner ``result`` object. This script does not use an LLM or mutate the run.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

FIELDS = [
    "run_id", "mode", "query_id", "scenario", "as_of", "question",
    "expected_abstention", "gold_answer_keywords", "gold_source_event_ids",
    "superseded_keywords", "visible_source_events", "answer", "recalled_contents",
    "recalled_source_event_ids", "recalled_validity", "retrieval_intent",
    "keyword_score_auxiliary",
    "candidate_labels_json",
    "answer_correct_0_or_1", "correct_source_0_or_1_or_na",
    "stale_fact_used_0_or_1_or_na", "review_note",
]


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def prepare(source: Path, destination: Path, dataset: Path | None = None) -> int:
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("评测结果必须是 JSON 对象")
    run_id = payload.get("run_id", "")
    mode = payload.get("mode", "")
    result = payload.get("result", payload)
    if not isinstance(result, dict):
        raise ValueError("评测结果缺少 result 对象")
    rows = result.get("query_results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("评测结果缺少逐题 query_results")
    mode = mode or result.get("mode", "")
    raw_dataset = json.loads(dataset.read_text(encoding="utf-8")) if dataset else None
    queries_by_id = (
        {item["query_id"]: item for item in raw_dataset["queries"]}
        if raw_dataset is not None
        else {}
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for item in rows:
            if not isinstance(item, dict):
                raise ValueError("query_results 包含非对象")
            gold = item.get("gold_metadata") or {}
            if not isinstance(gold, dict):
                gold = {}
            original_query = queries_by_id.get(item.get("query_id"))
            visible_events = []
            if original_query is not None:
                as_of = original_query.get("as_of")
                visible_events = [
                    {
                        "event_id": event["event_id"],
                        "timestamp": event["timestamp"],
                        "text": event["content"]["text"],
                    }
                    for event in raw_dataset["write_events"]
                    if event["tenant_id"] == original_query["tenant_id"]
                    and event["user_id"] == original_query["user_id"]
                    and (
                        as_of is None
                        or datetime.fromisoformat(event["timestamp"])
                        <= datetime.fromisoformat(as_of)
                    )
                ]
            writer.writerow({
                "run_id": run_id,
                "mode": mode,
                "query_id": item.get("query_id", ""),
                "scenario": item.get("scenario", ""),
                "as_of": item.get("as_of", ""),
                "question": item.get("query_text", ""),
                "expected_abstention": item.get("expected_abstention", False),
                "gold_answer_keywords": _encoded(item.get("expected_answer_keywords")),
                "gold_source_event_ids": _encoded(gold.get("gold_source_event_ids", [])),
                "superseded_keywords": _encoded(gold.get("superseded_keywords", [])),
                "visible_source_events": _encoded(visible_events),
                "answer": item.get("answer", ""),
                "recalled_contents": _encoded(item.get("recalled_contents", [])),
                "recalled_source_event_ids": _encoded(
                    item.get("recalled_source_event_ids", [])
                ),
                "recalled_validity": _encoded(item.get("recalled_validity", [])),
                "retrieval_intent": item.get("retrieval_intent", ""),
                "keyword_score_auxiliary": item.get("answer_keyword_score", ""),
                "candidate_labels_json": "",
            })
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    count = prepare(args.result, args.output, args.dataset)
    print(f"已输出 {count} 条待人工判定记录：{args.output}")


if __name__ == "__main__":
    main()
