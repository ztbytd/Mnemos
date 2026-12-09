"""
评测数据集加载器
"""
import json
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from ..metrics.matching import answer_keyword_score, score_retrieval
from .base import EvaluationDataset, Query, ScenarioType, WriteEvent


class DatasetLoader:
    """数据集加载器"""

    @staticmethod
    def load_from_json(file_path: Path) -> EvaluationDataset:
        """从 JSON 文件加载数据集"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        DatasetLoader._validate_raw_data(data)

        # 解析写入事件
        write_events = [
            WriteEvent(
                event_id=event["event_id"],
                tenant_id=event["tenant_id"],
                user_id=event["user_id"],
                session_id=event.get("session_id"),
                event_type=event["event_type"],
                content=event["content"],
                metadata=event.get("metadata"),
                timestamp=datetime.fromisoformat(event["timestamp"])
            )
            for event in data["write_events"]
        ]

        # 解析查询
        queries = [
            Query(
                query_id=query["query_id"],
                tenant_id=query["tenant_id"],
                user_id=query["user_id"],
                query_text=query["query_text"],
                expected_memory_keywords=query["expected_memory_keywords"],
                scenario=ScenarioType(query["scenario"]),
                metadata=query.get("metadata"),
                expected_answer_keywords=query.get("expected_answer_keywords"),
                as_of=(
                    datetime.fromisoformat(query["as_of"])
                    if query.get("as_of") is not None
                    else None
                ),
                expected_abstention=query.get("expected_abstention", False),
            )
            for query in data["queries"]
        ]

        return EvaluationDataset(
            name=data["name"],
            version=data["version"],
            description=data["description"],
            write_events=write_events,
            queries=queries,
            metadata=data.get("metadata")
        )

    @staticmethod
    def _validate_raw_data(data: Any) -> None:
        """Reject structurally invalid datasets before any provider call."""
        if not isinstance(data, dict):
            raise ValueError("数据集根节点必须是 JSON 对象")

        required = {"name", "version", "description", "write_events", "queries"}
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"数据集缺少字段: {', '.join(missing)}")
        if not isinstance(data["write_events"], list) or not data["write_events"]:
            raise ValueError("write_events 必须是非空列表")
        if not isinstance(data["queries"], list) or not data["queries"]:
            raise ValueError("queries 必须是非空列表")

        for collection, identifier in (("write_events", "event_id"), ("queries", "query_id")):
            for index, item in enumerate(data[collection]):
                if not isinstance(item, dict):
                    raise ValueError(f"{collection}[{index}] 必须是对象")
                for field in (identifier, "tenant_id", "user_id"):
                    value = item.get(field)
                    if not isinstance(value, str) or not value.strip() or len(value) > 128:
                        raise ValueError(f"{collection}[{index}].{field} 必须是非空字符串且不超过128字符")
                if item.get("metadata") is not None and not isinstance(item["metadata"], dict):
                    raise ValueError(f"{collection}[{index}].metadata 必须是对象")
                if collection == "queries" and (not isinstance(item.get("query_text"), str) or not item["query_text"].strip()):
                    raise ValueError(f"查询 {item[identifier]} 的 query_text 必须是非空字符串")
        if data.get("metadata") is not None and not isinstance(data["metadata"], dict):
            raise ValueError("metadata 必须是对象")

        event_ids = [event.get("event_id") for event in data["write_events"]]
        query_ids = [query.get("query_id") for query in data["queries"]]
        if None in event_ids or len(event_ids) != len(set(event_ids)):
            raise ValueError("write_events 中存在缺失或重复的 event_id")
        if None in query_ids or len(query_ids) != len(set(query_ids)):
            raise ValueError("queries 中存在缺失或重复的 query_id")

        for event in data["write_events"]:
            event_id = event.get("event_id", "<unknown>")
            if event.get("event_type") not in {"message", "action", "system"}:
                raise ValueError(f"事件 {event_id} 的 event_type 无效")
            content = event.get("content")
            if (
                not isinstance(content, dict)
                or content.get("role") not in {"user", "assistant"}
                or not isinstance(content.get("text"), str)
                or not content["text"].strip()
            ):
                raise ValueError(f"事件 {event_id} 的 content 必须包含有效 role 和 text")
            try:
                timestamp = datetime.fromisoformat(event["timestamp"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"事件 {event_id} 的 timestamp 无效") from exc
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(f"事件 {event_id} 的 timestamp 必须包含时区")

        events_by_scope: dict[tuple[Any, Any], list[tuple[datetime, str]]] = {}
        for event in data["write_events"]:
            scope = (event.get("tenant_id"), event.get("user_id"))
            events_by_scope.setdefault(scope, []).append(
                (datetime.fromisoformat(event["timestamp"]), event["content"]["text"])
            )

        for query in data["queries"]:
            query_id = query.get("query_id", "<unknown>")
            scope = (query.get("tenant_id"), query.get("user_id"))
            if scope not in events_by_scope:
                raise ValueError(f"查询 {query_id} 没有对应的写入事件")
            try:
                as_of = (
                    datetime.fromisoformat(query["as_of"])
                    if query.get("as_of") is not None
                    else None
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"查询 {query_id} 的 as_of 无效") from exc
            if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
                raise ValueError(f"查询 {query_id} 的 as_of 必须包含时区")
            visible_texts = [
                text
                for timestamp, text in events_by_scope[scope]
                if as_of is None or timestamp <= as_of
            ]
            if not visible_texts:
                raise ValueError(f"查询 {query_id} 在 as_of 时尚无对应写入事件")
            visible_ids = {event["event_id"] for event in data["write_events"]
                           if (event["tenant_id"], event["user_id"]) == scope
                           and (as_of is None or datetime.fromisoformat(event["timestamp"]) <= as_of)}
            for field in ("gold_source_event_ids", "optional_context_source_event_ids"):
                ids = (query.get("metadata") or {}).get(field, [])
                if (not isinstance(ids, list) or any(not isinstance(value, str) or value not in visible_ids for value in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError(f"查询 {query_id} 的 {field} 必须引用本用户查询时点可见的不同事件")
            abstention = query.get("expected_abstention", False)
            if not isinstance(abstention, bool):
                raise ValueError(f"查询 {query_id} 的 expected_abstention 必须是布尔值")
            if abstention != (query.get("scenario") == ScenarioType.ABSTENTION.value):
                raise ValueError(f"查询 {query_id} 的场景与 expected_abstention 不一致")
            if "expected_memories" in query:
                raise ValueError(
                    f"查询 {query_id} 使用了已废弃字段 "
                    "expected_memories；请改用 expected_memory_keywords"
                )
            groups = query.get("expected_memory_keywords")
            if not abstention and (
                not isinstance(groups, list)
                or not groups
                or any(
                    not isinstance(group, list)
                    or not group
                    or any(
                        not isinstance(keyword, str) or not keyword.strip()
                        for keyword in group
                    )
                    for group in groups
                )
            ):
                raise ValueError(
                    f"查询 {query_id} 的 "
                    "expected_memory_keywords 必须是非空关键词组列表"
                )
            if abstention and groups != []:
                raise ValueError(f"查询 {query_id} 的拒答题不得设置期望记忆")
            answer_keywords = query.get("expected_answer_keywords")
            if not abstention and (
                not isinstance(answer_keywords, list)
                or not answer_keywords
                or any(
                    not isinstance(keyword, str) or not keyword.strip()
                    for keyword in answer_keywords
                )
            ):
                raise ValueError(
                    f"查询 {query_id} 的 expected_answer_keywords 必须是非空字符串列表"
                )
            if abstention and answer_keywords not in (None, []):
                raise ValueError(f"查询 {query_id} 的拒答题不得设置回答关键词")
            if abstention:
                continue
            grounded, _, missing_grounding = score_retrieval(
                groups,
                visible_texts,
            )
            if missing_grounding:
                raise ValueError(
                    f"查询 {query_id} 有 {missing_grounding} 条期望记忆"
                    f"无法在源事件中独立定位（已定位 {grounded} 条）"
                )
            if answer_keyword_score(
                "\n".join(visible_texts),
                answer_keywords,
            ) != 1.0:
                raise ValueError(
                    f"查询 {query_id} 的回答关键词无法在对应源事件中完整定位"
                )

        metadata = data.get("metadata") or {}
        declared_events = metadata.get("total_events")
        declared_queries = metadata.get("total_queries")
        if declared_events is not None and declared_events != len(data["write_events"]):
            raise ValueError(
                f"metadata.total_events={declared_events}，实际为 {len(data['write_events'])}"
            )
        if declared_queries is not None and declared_queries != len(data["queries"]):
            raise ValueError(
                f"metadata.total_queries={declared_queries}，实际为 {len(data['queries'])}"
            )
        declared_scenarios = metadata.get("scenario_counts")
        if declared_scenarios is not None:
            actual_scenarios = dict(
                Counter(query.get("scenario") for query in data["queries"])
            )
            if declared_scenarios != actual_scenarios:
                raise ValueError("metadata.scenario_counts 与实际场景分布不一致")

    @staticmethod
    def namespace_for_run(
        dataset: EvaluationDataset, run_id: str
    ) -> EvaluationDataset:
        """Return a copy whose tenant IDs are unique to one evaluation run."""
        suffix = run_id.replace("-", "")[:12]
        tenant_ids = {
            item.tenant_id for item in [*dataset.write_events, *dataset.queries]
        }
        tenant_map = {
            tenant_id: f"eval_{suffix}_{tenant_id}"[:128]
            for tenant_id in tenant_ids
        }
        if len(set(tenant_map.values())) != len(tenant_map):
            raise ValueError("评测租户命名空间截断后发生冲突")
        return replace(
            dataset,
            write_events=[
                replace(item, tenant_id=tenant_map[item.tenant_id])
                for item in dataset.write_events
            ],
            queries=[
                replace(item, tenant_id=tenant_map[item.tenant_id])
                for item in dataset.queries
            ],
            metadata={
                **(dataset.metadata or {}),
                "evaluation_run_id": run_id,
                "isolated_namespace": True,
            },
        )
