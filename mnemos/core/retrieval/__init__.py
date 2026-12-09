"""召回模块

提供完整的记忆召回能力:
- 多路召回器 (semantic, keyword, temporal)
- 重排序 (reranker)
- 证据链组装 (evidence)
- 召回服务 (service)
"""

from mnemos.core.retrieval.service import RecallService
from mnemos.core.retrieval.reranker import MemoryReranker
from mnemos.core.retrieval.evidence import (
    EvidenceAssembler,
    MemoryWithEvidence,
    SourceReference,
    ValidPeriod,
)
from mnemos.core.retrieval.retrievers import (
    SemanticRetriever,
    KeywordRetriever,
    TemporalRetriever,
    TimeRange,
)

__all__ = [
    # 服务
    "RecallService",
    # 召回器
    "SemanticRetriever",
    "KeywordRetriever",
    "TemporalRetriever",
    "TimeRange",
    # 重排序
    "MemoryReranker",
    # 证据链
    "EvidenceAssembler",
    "MemoryWithEvidence",
    "SourceReference",
    "ValidPeriod",
]
