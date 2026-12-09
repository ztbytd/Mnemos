"""
评测数据集基类和数据模型
"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryType(str, Enum):
    """记忆类型"""
    FACT = "fact"
    PREFERENCE = "preference"
    EVENT = "event"
    PROFILE = "profile"
    GOAL = "goal"


class ScenarioType(str, Enum):
    """评测场景类型"""
    SIMPLE_RECALL = "simple_recall"  # 简单召回
    MULTI_HOP = "multi_hop"  # 多跳推理
    TEMPORAL = "temporal"  # 时序推理
    CONFLICT = "conflict"  # 冲突处理
    UPDATE = "update"  # 更新场景
    ABSTENTION = "abstention"  # 证据不足时拒答


@dataclass
class WriteEvent:
    """写入事件"""
    event_id: str
    tenant_id: str
    user_id: str
    session_id: Optional[str]
    event_type: str
    content: Dict[str, Any]
    metadata: Optional[Dict[str, Any]]
    timestamp: datetime


@dataclass
class Query:
    """查询请求"""
    query_id: str
    tenant_id: str
    user_id: str
    query_text: str
    # 每个内层列表描述一条期望记忆，列表中的关键词必须同时出现。
    # 这避免使用模型生成文本的整句相等作为判定标准。
    expected_memory_keywords: List[List[str]]
    scenario: ScenarioType
    metadata: Optional[Dict[str, Any]]
    expected_answer_keywords: Optional[List[str]] = None
    # Only events at or before this instant are visible to the query.
    # None retains the legacy behavior: query after every write.
    as_of: Optional[datetime] = None
    expected_abstention: bool = False


@dataclass
class EvaluationDataset:
    """评测数据集"""
    name: str
    version: str
    description: str
    write_events: List[WriteEvent]
    queries: List[Query]
    metadata: Optional[Dict[str, Any]] = None

    def __len__(self) -> int:
        return len(self.queries)

    def get_scenario_queries(self, scenario: ScenarioType) -> List[Query]:
        """获取特定场景的查询"""
        return [q for q in self.queries if q.scenario == scenario]
