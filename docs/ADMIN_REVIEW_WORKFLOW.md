# 记忆复核工作流操作手册

## 文档版本

| 项 | 内容 |
|---|---|
| 版本 | v1.0 |
| 状态 | 正式版 |
| 创建日期 | 2026-07-07 |
| 适用于 | Mnemos 第二阶段 (Milestone 2.2) |

---

## 概述

本手册介绍如何使用 Mnemos 的证据链下钻和复核工作流功能，帮助管理员：
- 接收和处理用户对可疑记忆的反馈
- 追溯记忆到 L0 原文和上下文
- 查看完整的冲突链路历史
- 判断记忆是否准确并采取相应措施

---

## 核心概念

### 证据链 (Evidence Chain)

每条 L1 结构化记忆都携带 `source_event_ids`，指向其来源的 L0 原始事件。通过证据链可以：
- 追溯到原始对话内容
- 查看抽取时的上下文
- 验证抽取是否准确

### 冲突链路 (Conflict Chain)

当新记忆与旧记忆冲突时，系统不会删除旧记忆，而是：
- 标记旧记忆失效 (`valid_to` 设置为当前时间)
- 建立双向指针 (`supersedes_id` 和 `superseded_by_id`)
- 形成完整的冲突历史链路

### 反馈状态

| 状态 | 说明 |
|---|---|
| `pending` | 用户刚提交，等待管理员处理 |
| `reviewed` | 管理员已复核，正在处理中 |
| `resolved` | 已处理完成，问题解决 |

### 反馈类型

| 类型 | 说明 |
|---|---|
| `incorrect` | 记忆内容错误 |
| `outdated` | 记忆已过时 |
| `conflict` | 记忆与其他信息冲突 |
| `correct` | 用户确认记忆正确 |

---

## 复核工作流

### 完整流程图

```
用户标记可疑记忆
    ↓
创建 feedback 记录 (status=pending)
    ↓
管理员查看待处理反馈列表
    ↓
选择一条反馈进行复核
    ↓
查看记忆的源事件 + 上下文
    ↓
查看冲突链路历史
    ↓
判断处理方式：
    ├─ 内容错误但可修正 → 创建新版本 + 旧版本失效
    ├─ 整条记忆不应存在 → 标记失效
    └─ 实际正确 → 确认结论，不修改记忆
    ↓
治理动作、审计记录和反馈关闭在同一事务内完成
```

---

## API 使用指南

### 1. 创建反馈

**端点**: `POST /api/v1/admin/feedback`

**用途**: 用户或管理员标记可疑记忆

**请求示例**:
```bash
curl -X POST "http://localhost:8000/api/v1/admin/feedback" \
  -H "Content-Type: application/json" \
  -d '{
    "memory_id": 123,
    "feedback_type": "incorrect",
    "comment": "用户生日记录错误，实际是 1992 年而非 1990 年",
    "reporter": "user_456"
  }'
```

**响应示例**:
```json
{
  "id": 1,
  "memory_id": 123,
  "feedback_type": "incorrect",
  "comment": "用户生日记录错误，实际是 1992 年而非 1990 年",
  "reporter": "user_456",
  "status": "pending",
  "resolution_note": null,
  "resolved_by": null,
  "created_at": "2026-07-07T10:30:00Z",
  "resolved_at": null
}
```

---

### 2. 查询待处理反馈

**端点**: `GET /api/v1/admin/feedback?status=pending`

**用途**: 管理员查看所有待处理的反馈

**请求示例**:
```bash
curl "http://localhost:8000/api/v1/admin/feedback?status=pending&limit=20"
```

**响应示例**:
```json
[
  {
    "id": 1,
    "memory_id": 123,
    "feedback_type": "incorrect",
    "comment": "生日错误",
    "reporter": "user_456",
    "status": "pending",
    "created_at": "2026-07-07T10:30:00Z"
  },
  {
    "id": 2,
    "memory_id": 124,
    "feedback_type": "outdated",
    "comment": "职位信息已更新",
    "reporter": "user_789",
    "status": "pending",
    "created_at": "2026-07-07T11:00:00Z"
  }
]
```

**过滤参数**:
- `status`: 按状态过滤 (`pending`, `reviewed`, `resolved`)
- `feedback_type`: 按反馈类型过滤
- `limit`: 返回数量限制 (默认 50)
- `offset`: 偏移量，用于分页

---

### 3. 查看记忆的源事件和上下文

**端点**: `GET /api/v1/admin/memories/{memory_id}/sources`

**用途**: 管理员复核时，查看记忆的原始对话上下文，判断抽取是否准确

**请求示例**:
```bash
curl "http://localhost:8000/api/v1/admin/memories/123/sources?context_window=2"
```

**参数说明**:
- `context_window`: 上下文窗口大小，前后各取 N 条消息 (默认 2，最大 10)

**响应示例**:
```json
{
  "memory_id": 123,
  "memory_content": "用户生日是 1990 年 1 月 1 日",
  "memory_type": "fact",
  "confidence": 0.85,
  "source_events": [
    {
      "event_id": "550e8400-e29b-41d4-a716-446655440000",
      "event_type": "message",
      "content": {
        "role": "user",
        "text": "我的生日是 1990 年 1 月 1 日"
      },
      "context": [
        {
          "event_id": "...",
          "event_type": "message",
          "content": {
            "role": "assistant",
            "text": "请问您的生日是？"
          },
          "created_at": "2026-07-01T10:00:00Z"
        },
        {
          "event_id": "...",
          "event_type": "message",
          "content": {
            "role": "user",
            "text": "哦，我记错了，应该是 1992 年"
          },
          "created_at": "2026-07-01T10:02:00Z"
        }
      ],
      "created_at": "2026-07-01T10:01:00Z",
      "metadata": {}
    }
  ]
}
```

**复核要点**:
1. 检查 `content` 字段，看原始对话内容
2. 查看 `context` 中的前后消息，判断是否有纠正或补充
3. 对比 `memory_content` 和源事件，判断抽取是否准确
4. 上例中，用户在后续消息中纠正了年份，但记忆仍记录为 1990 年，说明抽取有问题

---

### 4. 查看冲突链路

**端点**: `GET /api/v1/admin/memories/{memory_id}/trace`

**用途**: 查看记忆的完整冲突历史

**请求示例**:
```bash
curl "http://localhost:8000/api/v1/admin/memories/123/trace?direction=both"
```

**参数说明**:
- `direction`: 追溯方向
  - `backward`: 这条记忆替代了什么 (向后追溯)
  - `forward`: 这条记忆后来被什么替代了 (向前追溯)
  - `both`: 完整链路 (默认)

**响应示例**:
```json
{
  "memory_id": 123,
  "total_nodes": 3,
  "chain": [
    {
      "memory_id": "uuid-1",
      "content": "用户职位是工程师",
      "memory_type": "fact",
      "confidence": 0.8,
      "valid_from": "2026-01-01T00:00:00Z",
      "valid_to": "2026-03-01T00:00:00Z",
      "supersedes_id": null,
      "superseded_by_id": 122,
      "created_at": "2026-01-01T00:00:00Z"
    },
    {
      "memory_id": "uuid-2",
      "content": "用户职位是高级工程师",
      "memory_type": "fact",
      "confidence": 0.85,
      "valid_from": "2026-03-01T00:00:00Z",
      "valid_to": "2026-06-01T00:00:00Z",
      "supersedes_id": 121,
      "superseded_by_id": 123,
      "created_at": "2026-03-01T00:00:00Z"
    },
    {
      "memory_id": "uuid-3",
      "content": "用户职位是技术主管",
      "memory_type": "fact",
      "confidence": 0.9,
      "valid_from": "2026-06-01T00:00:00Z",
      "valid_to": null,
      "supersedes_id": 122,
      "superseded_by_id": null,
      "created_at": "2026-06-01T00:00:00Z"
    }
  ]
}
```

**链路解读**:
- 链路按时间顺序排列（从旧到新）
- `valid_to` 为 `null` 的是当前有效记忆
- `supersedes_id` 指向被替代的旧记忆
- `superseded_by_id` 指向替代本记忆的新记忆
- 可以看到用户职位的完整演变历史

---

### 5. 一键修正并关闭反馈

**端点**: `POST /api/v1/memories/{memory_id}/correct`

该操作不会覆盖历史记录。系统会写入一条 L0 人工治理事件、创建新的 L1 版本、失效旧版本、建立双向取代链，并写入不可变审计记录。传入 `feedback_id` 时会在同一数据库事务内关闭对应反馈。

```bash
curl -X POST "http://localhost:8000/api/v1/memories/123/correct" \
  -H "X-Admin-Key: $ADMIN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "用户生日是 1992 年 1 月 1 日",
    "reason": "已核对原始对话中的用户纠正信息",
    "operator": "admin_zhang",
    "feedback_id": 1
  }'
```

若模型/向量服务暂未接入，治理操作仍会成功，新版本可参与关键词召回，响应中的 `vector_indexed` 为 `false`。接入模型后新修正可正常生成向量。

### 6. 标记失效并关闭反馈

**端点**: `POST /api/v1/memories/{memory_id}/invalidate`

请求中携带 `reason` 和可选 `feedback_id`，可在同一事务内完成失效、审计与反馈关闭。

### 7. 单独更新反馈状态

**端点**: `PUT /api/v1/admin/feedback/{feedback_id}`

**用途**: 管理员标记反馈的处理状态

**请求示例 (标记为已复核)**:
```bash
curl -X PUT "http://localhost:8000/api/v1/admin/feedback/1" \
  -H "Content-Type: application/json" \
  -d '{
    "status": "reviewed",
    "resolution_note": "已查看源事件，确认生日错误。用户在后续消息中纠正为 1992 年，但系统未捕捉到。",
    "resolved_by": "admin_zhang"
  }'
```

**请求示例 (标记为已解决)**:
```bash
curl -X PUT "http://localhost:8000/api/v1/admin/feedback/1" \
  -H "Content-Type: application/json" \
  -d '{
    "status": "resolved",
    "resolution_note": "已创建新记忆并标记旧记忆失效。",
    "resolved_by": "admin_zhang"
  }'
```

**响应示例**:
```json
{
  "id": 1,
  "memory_id": 123,
  "feedback_type": "incorrect",
  "comment": "生日错误",
  "reporter": "user_456",
  "status": "resolved",
  "resolution_note": "已创建新记忆并标记旧记忆失效。",
  "resolved_by": "admin_zhang",
  "created_at": "2026-07-07T10:30:00Z",
  "resolved_at": "2026-07-07T14:20:00Z"
}
```

---

## 典型场景处理

### 场景 1: 记忆内容确实错误

**问题**: 用户反馈"生日记录错误"

**处理步骤**:
1. 查看源事件和上下文
2. 发现用户在后续消息中纠正了信息，但系统未捕捉
3. 在人工复核页选择“修正内容并建立新版本”
4. 填写修正内容与依据并执行；系统原子完成版本链、审计和反馈关闭

---

### 场景 2: 抽取不准确但源头正确

**问题**: 用户说"我不喜欢红色"，但被抽取为"用户喜欢红色"

**处理步骤**:
1. 查看源事件，确认原文包含否定词
2. 判断是 LLM 抽取逻辑问题
3. 记录抽取失败案例，用于改进 Prompt
4. 标记旧记忆失效
5. 触发重新抽取或手动创建正确记忆
6. 更新反馈状态为 `resolved`

---

### 场景 3: 源头信息就错了

**问题**: 用户反馈记忆错误，但追溯到源事件发现用户当时说的就是错的

**处理步骤**:
1. 查看源事件，确认原文内容
2. 判断是用户自己说错了，而非系统抽取问题
3. 保留 L0 原始事件不变，避免破坏证据链
4. 使用“修正内容并建立新版本”创建正确记忆，并在修正依据中注明“原始陈述有误”
5. 系统保留旧记忆、来源事件、替代关系和治理审计记录
6. 同步将反馈更新为 `resolved`

---

### 场景 4: 冲突链路异常

**问题**: 反馈说有冲突，需要查看完整历史

**处理步骤**:
1. 使用冲突链路追溯 API
2. 查看完整的演变历史
3. 判断哪个版本是正确的
4. 必要时在记忆详情中一键回滚到上一版本
5. 更新反馈状态

---

## 统计和监控

### 查看待处理数量

```bash
# 所有待处理
curl "http://localhost:8000/api/v1/admin/feedback?status=pending" | jq 'length'

# 按类型统计
curl "http://localhost:8000/api/v1/admin/feedback?status=pending&feedback_type=incorrect" | jq 'length'
```

### 定期复核建议

- **每日**: 检查 `pending` 状态的反馈，优先处理 `incorrect` 类型
- **每周**: 查看 `resolved` 反馈的处理质量，分析常见问题
- **每月**: 统计反馈类型分布，识别系统性问题

---

## 最佳实践

### 1. 上下文窗口选择

- **默认使用 2**: 前后各 2 条消息，足以判断大部分情况
- **复杂对话使用 5**: 多轮对话或话题切换频繁时
- **性能考虑**: 窗口越大查询越慢，按需调整

### 2. 反馈备注规范

**好的备注**:
```
已复核源事件 (event_id: xxx)。用户在第 3 条消息中纠正了信息，
但系统只抽取了第 1 条消息的内容。已创建新记忆 (memory_id: yyy) 
并标记旧记忆失效。
```

**不好的备注**:
```
已处理
```

### 3. 优先级处理

**高优先级**:
- `incorrect` 类型且影响核心功能
- 多个用户反馈同一问题
- 涉及敏感信息 (隐私、财务等)

**低优先级**:
- `correct` 类型的确认性反馈
- 单一用户的偏好调整

---

## 故障排查

### 问题: 无法查看源事件

**可能原因**:
- `source_event_ids` 为空或无效
- L0 原始事件已被清理 (不应该发生)

**解决方法**:
1. 检查 `structured_memories` 表的 `source_event_ids` 字段
2. 查询 `raw_events` 表确认事件是否存在
3. 如果事件缺失，联系系统管理员

### 问题: 上下文不完整

**可能原因**:
- 前后消息被删除
- 时间戳异常

**解决方法**:
- 适当增大 `context_window` 参数
- 检查 `raw_events` 的时间戳是否正确

---

## 后续增强

- [ ] 批量处理反馈
- [x] 反馈仪表板 (Web UI)
- [ ] 自动检测可疑记忆 (低置信度 + 多次召回但未被使用)
- [x] 回滚到历史版本
- [ ] 反馈导出和分析报告

---

## 相关文档

- [评测数据、运行与复核](EVALUATION.md) - 当前评测规则
- [开发指南](DEVELOPMENT.md) - 开发文档
- [API 文档](http://localhost:8000/docs) - FastAPI 自动生成的 API 文档

---

**文档维护者**: 请在功能更新时同步更新本手册  
**最后更新**: 2026-09-06
