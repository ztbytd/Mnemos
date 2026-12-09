# Mnemos 架构设计

Mnemos 系统架构详解，帮助开发者深入理解系统设计。

---

## 核心设计理念

### 问题陈述

**现有 Agent 记忆系统的核心问题**：记错了没人知道。

- LLM 抽取不可靠（幻觉、偏见）
- 向量召回有损失（语义漂移）
- 长期运行必然积累错误
- **精度衰减不可见、无法定位、不可修正**

### Mnemos 的解决方案

> **"精度必然衰减，系统要让衰减可观测、可定位、可回滚"**

**核心机制**：
1. **失效标记而非删除** - 冲突不丢信息
2. **完整的证据链** - 每条记忆可追溯到 L0 原文
3. **置信度标注** - 精度可观测
4. **人工复核工作流** - 精度可修正

---

## 系统架构概览

```
┌─────────────────────────────────────────────────────────┐
│                     接入层                               │
│  MCP Server  │  CLI 工具  │  Python SDK  │  HTTP API   │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                     API 层                               │
│  Write API   │  Recall API  │  Admin API  │  Health    │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   业务逻辑层                             │
│  写入 Pipeline          │         召回 Pipeline         │
│  ├─ 分类器              │         ├─ 意图识别           │
│  ├─ 抽取器              │         ├─ 多路召回           │
│  └─ 冲突检测            │         ├─ Reranker           │
│                          │         └─ 证据链组装         │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   存储层                                 │
│  L0: raw_events         (原样存储，精度兜底)            │
│  L1: structured_memories (结构化，主检索目标)           │
│  L2: vector_memories    (向量化，高效召回)              │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                 基础设施层                               │
│  PostgreSQL + pgvector  │  Redis  │  Celery  │  LLM    │
└─────────────────────────────────────────────────────────┘
```

---

## 分层存储架构

### L0 - 原样层（Raw Events）

**职责**：精度兜底

- 原样存储用户消息，不做任何加工
- 永不删除，完整保留历史
- 作为证据链的起点

**数据结构**：
```sql
CREATE TABLE raw_events (
    id BIGSERIAL PRIMARY KEY,
    event_id TEXT UNIQUE NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    content JSONB NOT NULL,      -- 原始内容
    session_id TEXT,
    created_at TIMESTAMPTZ NOT NULL
);
```

### L1 - 结构化层（Structured Memories）

**职责**：主检索目标

- LLM 抽取的结构化记忆
- 带置信度、时效、冲突链路
- 支持全文检索和时序过滤

**数据结构**：
```sql
CREATE TABLE structured_memories (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    content TEXT NOT NULL,
    source_event_ids TEXT[] NOT NULL,  -- 证据链
    confidence FLOAT NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ,              -- 失效标记
    supersedes_id BIGINT,               -- 冲突链路（前向）
    superseded_by_id BIGINT,            -- 冲突链路（后向）
    created_at TIMESTAMPTZ NOT NULL
);
```

### L2 - 向量层（Vector Memories）

**职责**：高效召回

- 高召回价值的记忆才晋升到 L2
- 向量化存储，支持语义检索
- 定期更新，保持新鲜度

**数据结构**：
```sql
CREATE TABLE vector_memories (
    id BIGSERIAL PRIMARY KEY,
    memory_id BIGINT NOT NULL REFERENCES structured_memories(id),
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    embedding vector(3072) NOT NULL,  -- text-embedding-3-large 完整向量
    last_recalled_at TIMESTAMPTZ,
    recall_count INT DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL
);
```

**晋升策略**：
- 高置信度（> 0.8）
- 重要类型（preference, fact, goal）
- 最近常用（高召回频率）

---

## 写入 Pipeline

### 流程图

```
用户消息
  ↓
L0 原样写入（立即返回）
  ↓
来源角色与非空文本检查
  ↓
值得抽取？
  ├─ 否 → 结束
  └─ 是 → Celery 异步队列
           ↓
       读取同作用域当前记忆 → LLM 抽取
           ↓
       校验 assert / replace / retract 与目标 ID
           ↓
       L1 新增或标记旧版本失效
           ↓
       L2 晋升（如符合条件）
```

### 1. 分类器（Extraction Classifier）

**目标**：只排除不能作为用户事实来源的消息，避免关键词规则漏掉短事实。

`message` 事件仅在角色为 `user` 且有非空文本时进入抽取队列；
助手消息不会反向固化为用户记忆。`action` 和 `system` 事件按现有事件来源规则进入队列。
消息是否包含值得长期保存的事实，由抽取模型判断。此做法减少前置漏检，
但会增加模型调用量。异步任务对同一租户和用户串行处理；当前有效记忆超过
`extraction_context_limit` 时停止抽取，避免在不完整上下文中错误覆盖。

### 2. 抽取器（Memory Extractor）

**目标**：结构化抽取记忆

抽取器接收来源文本、事件时间及同租户／用户／Agent 的当前未撤销记忆，
输出原子陈述。类型为 `fact`（事实）、`profile`（画像）、
`preference`（偏好）、`event`（事件或日程）和 `goal`（持续目标）。
固定周期活动属于 `event`；尚未完成的目标属于 `goal`，不能写成已发生事实。

每项输出包含类型、内容、抽取置信度、可选结构化字段、事实时间语义，
以及 `assert`、`replace` 或 `retract` 操作。模型只能引用本次提供的
目标 ID；格式、时间区间和目标范围由代码校验。事实时间可用来源事件时间
解释相对表达，但未知的事实起止时间保持为空。

### 3. 冲突检测器（Conflict Detector）

**目标**：在有明确更新证据时维护记忆版本，避免仅因主题或向量相似就覆盖并存事实。

抽取模型根据来源消息与当前记忆提出操作和目标 ID。`assert` 只新增记忆；
`replace` 必须明确指定一条旧记忆，代码检查它仍有效且属于同一租户、用户和
Agent，再将旧记录的 `valid_to` 设为处理时间，建立双向替代关系；
`retract` 仅标记指定旧记录失效，并把撤回事件加入来源。原始事件和历史版本
均保留。事实本身的时间区间使用独立的 `fact_valid_from / fact_valid_to`，
不与记录版本的生效、失效时间混用。

模型的目标识别仍可能出错；代码负责验证目标合法性，不凭向量相似度或相同
属性名自动推断事实矛盾。人工复核可通过来源下钻和治理接口纠正或回滚结果。

---

## 召回 Pipeline

### 流程图

```
查询
  ↓
意图识别（chat/task/review/history/unknown）
  ↓
路由：chat/unknown 停止检索；其余选择召回策略
  ↓
三路顺序召回（异步路径共用一个 AsyncSession）：
  ├─ 语义召回（L2 向量检索）
  ├─ 关键词召回（L1 线索匹配）
  └─ 时序召回（L1 时间过滤）
  ↓
RRF 融合排序
  ↓
实体锚定与同主体扩展（有明确线索时）
  ↓
记忆置信度与事实时间过滤
  ↓
证据选择（无足够证据则返回空集）
  ↓
证据链组装
  ↓
Token budget 控制
  ↓
REVIEW：仅对最终选中的记忆按租户／用户／Agent 读取 L0 原始事件
  ↓
返回结果
```

### 1. 意图识别（Intent Classifier）

**目标**：根据查询判断用户意图，动态调整召回策略

**意图类型**：
- **CHAT**：闲聊，跳过个人记忆检索
- **TASK**：任务执行，高精度召回
- **REVIEW**：复核验证，启用 L0 下钻
- **HISTORY**：需要旧版本时允许召回失效记录
- **UNKNOWN**：请求对象或操作不明确，跳过个人记忆检索

**策略配置**：
```python
CHAT: {
    "retrieve_memory": False
}

TASK: {
    "semantic": 0.5,
    "keyword": 0.4,
    "temporal": 0.1,
    "min_confidence": 0.7,
    "show_evidence": True
}

REVIEW: {
    "semantic": 0.4,
    "keyword": 0.5,
    "temporal": 0.1,
    "min_confidence": 0.0,
    "enable_l0_drill": True
}

HISTORY: {"retrieve_memory": True, "include_inactive": True}
UNKNOWN: {"retrieve_memory": False}
```

### 2. 多路召回（Multi-Route Retrieval）

#### 语义召回（Semantic Retrieval）
```python
# L2 向量检索
SELECT * FROM vector_memories
WHERE tenant_id = ? AND user_id = ?
ORDER BY embedding <=> query_embedding
LIMIT ?
```

#### 关键词召回（Keyword Retrieval）
```python
# L1 线索的 ILIKE 匹配（当前实现）
SELECT * FROM structured_memories
WHERE tenant_id = ? AND user_id = ?
AND agent_id = ?
AND (content ILIKE ? OR content ILIKE ?)
AND valid_to IS NULL  -- include_inactive=true 时省略此条件
ORDER BY created_at DESC
LIMIT ?
```

#### 时序召回（Temporal Retrieval）
```python
# L1 时间过滤
SELECT * FROM structured_memories
WHERE tenant_id = ? AND user_id = ?
AND valid_from <= now()
AND (valid_to IS NULL OR valid_to > now())
ORDER BY created_at DESC
LIMIT ?
```

### 3. RRF 融合排序（Reciprocal Rank Fusion）

**算法**：
```python
def rrf_score(ranks: Dict[str, int], k: int = 60) -> float:
    score = 0.0
    for rank in ranks.values():
        score += 1.0 / (k + rank)
    return score
```

**优势**：
- 无需调参
- 平衡多路结果
- 鲁棒性强

### 4. 证据链组装（Evidence Assembly）

**目标**：为每条召回结果附加来源 ID；REVIEW 在证据选择后读取原始事件。

原文查询限定同一租户、用户和 Agent，并只读取最终放行记忆的
`source_event_ids`。聊天回答区分提炼记忆与 L0 原始事件；若原文缺失，
不能把记忆摘要当作原话。证据选择依赖原文时，TASK/HISTORY 也随答案交付
已核验的 L0；预算不足时压缩或拒绝整个证据组，不能悄悄丢掉必要依据。

回答阶段与证据选择共享 `answer_plan`：保留原问题、记录查询或实时核实的
解释、来源指针和推断风险。时间检索提示中的“当前”不自动增加“必须证明
查询当天仍然成立”的要求。模型负责判断原文是否回答问题；程序核验来源
属于已选证据、已实际交付且时间有效，不把引用合法等同于语义正确。

单一需求、单条直接证据、无身份桥接或冲突时，程序引用完整用户原句并
附上来源，保留否定、计划和时间限定，不再次调用模型生成或复核答案。
没有依据的个人事实问题或无法完成的实时核实使用限定范围的拒答模板。
多轮上下文、推断、多项需求或部分证据仍走模型组织答案和一次语义复核；
复核 JSON 不合法最多纠正一次，不再围绕已验证的回答计划反复改写、复核。
缺少有效计划时保留原有回退路径。聊天、流式聊天和 Mnemos 评测共用此逻辑，
独立基线保持各自路径。程序直出标记 `program_verified`，语义覆盖标记
`not_checked`，不伪装成一次独立模型复核通过。

```python
class RecallResult:
    memory_id: int
    content: str
    confidence: float
    valid_period: Tuple[datetime, Optional[datetime]]
    source_ref: SourceReference  # 证据链！
    
class SourceReference:
    event_ids: List[str]
    can_drill_down: bool
    drill_down_url: Optional[str]
```

---

## 核心差异化能力

### 1. 失效标记而非删除

**传统方案（Mem0/MemPalace）**：
```python
# 冲突时直接删除
if conflict:
    db.delete(old_memory)
    db.insert(new_memory)
# 历史信息丢失！无法回溯！
```

**Mnemos 方案**：
```python
# 冲突时标记失效
if conflict:
    old_memory.valid_to = now()
    old_memory.superseded_by_id = new_memory.id
    new_memory.supersedes_id = old_memory.id
    db.update(old_memory)
    db.insert(new_memory)
# 完整历史保留！可双向追溯！
```

**价值**：
- 人工复核时可查看冲突历史
- 错误修正后可回滚
- 审计和调试更容易

### 2. 完整的证据链追溯

**实现**：
```python
# 写入时记录证据链
memory.source_event_ids = [event1.id, event2.id]

# 召回时强制携带证据
result.source_ref = {
    "event_ids": memory.source_event_ids,
    "can_drill_down": True
}

# REVIEW 对最终选中的记忆读取同作用域的 L0 原始事件
results = await evidence_assembler.attach_source_events_async(
    results, tenant_id, user_id, agent_id,
)
```

**价值**：
- 精度可观测（能看到原文）
- 精度可定位（找出抽取错误）
- 精度可修正（人工复核纠错）

### 3. 人工复核工作流

**流程**：
```
用户标记可疑记忆
  ↓
创建 feedback 记录（pending）
  ↓
管理员查看原文 + 上下文
  ↓
判断：
  ├─ 确实错误 → 标记失效 + 创建正确记忆
  ├─ 抽取不准 → 触发重新抽取
  └─ 实际正确 → 关闭反馈
  ↓
feedback 状态更新（reviewed/resolved）
```

**管理员 API**：
- `GET /admin/memories/{id}/sources` - 查看原文+上下文
- `GET /admin/memories/{id}/trace` - 追溯冲突链路
- `POST /admin/feedback` - 创建反馈
- `PUT /admin/feedback/{id}` - 处理反馈

---

## 技术选型

### 为什么选择 PostgreSQL + pgvector？

**相比图数据库（Neo4j）**：
- ✅ 部署简单（无需额外数据库）
- ✅ 运维成本低
- ✅ 关系模型足以表达冲突链路
- ✅ 向量检索性能满足需求

**pgvector 性能**：
- 支持 HNSW 索引
- 百万级数据 < 100ms
- 满足记忆系统需求

### 为什么选择 Celery 异步任务？

**好处**：
- 写入立即返回，用户体验好
- LLM 调用不阻塞主流程
- 失败自动重试
- 支持分布式扩展

**队列设计**：
```
统一抽取队列并发消费；以 tenant_id + user_id 的 PostgreSQL advisory lock 保证同用户顺序
→ 同一用户的抽取任务串行执行
→ 不同用户并行处理
→ 避免冲突竞态
```

---

## 性能指标

### 目标性能

| 指标 | 目标 | 说明 |
|------|------|------|
| 写入 QPS | > 50 | L0 写入 + 异步返回 |
| 召回 P95 延迟 | < 500ms | 多路召回 + 融合排序 |
| 抽取延迟 | < 5s | LLM 调用（异步） |
| 存储成本 | ~1GB/10万事件 | 包含 L0/L1/L2 |

### 实际性能

（需要在真实环境中测试）

---

## 扩展性设计

### 水平扩展

**API 层**：无状态，可任意扩展
```
Load Balancer
  ├─ API Instance 1
  ├─ API Instance 2
  └─ API Instance 3
```

**Celery Worker**：按用户 hash 分区
```
User ID hash → Queue 0-9 → Worker Pool
```

**数据库**：分租户分片（如需要）
```
tenant_id → Shard 0-N → PostgreSQL Instance
```

---

## 下一步阅读

- **[开发指南](DEVELOPMENT.md)** - 参与 Mnemos 开发
- **[评测数据、运行与复核](EVALUATION.md)** - 当前评测数据与规则

---

**文档版本**: v1.0  
**最后更新**: 2026-07-08
