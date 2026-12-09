# 记忆类型与时间语义

该规范是抽取 Prompt、异步 Worker、评测回放和客户端展示的统一口径。

## 类型定义

| 类型 | 定义 | 典型属性 |
|---|---|---|
| `profile` | 姓名、昵称、身份标识等稳定画像字段 | `name`、`alias`、`identity` |
| `fact` | 用户的客观状态或属性，可以记录当前值和有来源支持的过去值 | `residence`、`occupation`、`birth_date` |
| `preference` | 喜欢、不喜欢、忌口和选择倾向，不包含固定周期日程 | `food_preference`、`drink_preference`、`activity_preference` |
| `event` | 已发生、将发生或按固定周期发生的事情 | `past_event`、`scheduled_event`、`recurring_activity` |
| `goal` | 用户明确想达成或正在推进的持续目标，不等于一次性日程或已完成事实 | `graduation_goal`、`license_goal` |

职业统一归为 `fact`，不归为 `profile`；住所同样归为 `fact`。这两个字段会随时间变化，需要继续使用现有的失效标记和证据链处理更新。

## 分类与校验规则

抽取模型根据来源事件和同作用域当前记忆决定语义类型。代码只校验类型是否合法，
并规范化 `structured_data.attribute` 的大小写、空格和连字符；不会再根据中文
关键词、属性白名单或周期表达擅自改写模型给出的类型。

分类边界由抽取 Prompt 约束：

- 姓名和身份标识归 `profile`；住所、职业等可变化状态归 `fact`。
- 喜好和选择倾向归 `preference`；固定周期活动、已发生事件及确定日程归 `event`。
- 持续追求且尚未完成的目标归 `goal`；单次安排归 `event`，已经取得的结果按事实或事件记录。
- 目标取消时可 `retract`，目标改变时可 `replace`，但必须明确指定本次上下文中的旧记忆 ID，且代码会校验作用域与有效状态。

分类与属性名规范化不得擅自修改以下字段。抽取结果另有两项有来源约束的纠错：无效时间字段按下文解析或清空；原文只有单个星期几时，频率守卫可删除模型额外补出的“每周”（见下文）。

- `content`
- `confidence`
- `structured_data.value`
- `structured_data.polarity`
- `structured_data.cardinality`
- 来源事件与证据链

## 边界示例

| 输入语义 | 类型 | 属性 |
|---|---|---|
| 我叫张三 | `profile` | `name` |
| 我住在杭州 | `fact` | `residence` |
| 我从事软件开发 | `fact` | `occupation` |
| 我喜欢骑自行车 | `preference` | `activity_preference` |
| 我不喜欢香菜 | `preference` | `food_preference` |
| 我明天下午三点开会 | `event` | `scheduled_event` |
| 我每周六上午骑自行车 | `event` | `recurring_activity` |
| 我喜欢和朋友一起旅行 | `preference` | `companion_preference` |
| 我想在年底前完成毕业论文 | `goal` | `graduation_goal` |
| 我明天下午参加论文答辩 | `event` | `scheduled_event` |
| 我已经完成毕业论文 | `fact` 或 `event`，依据原文语义 | `graduation_status` 或 `past_event` |

类型校验位于 `mnemos/core/ingestion/taxonomy.py`，抽取边界位于
`mnemos/core/ingestion/extractor.py` 的 Prompt，版本目标校验位于抽取及持久化流程。

## 事实时间与记录版本

`structured_memories.valid_from / valid_to` 描述**记忆记录的版本生命周期**，不能直接解释为事实在现实中成立的时间。`fact_time_scope` 是可选线索：没有可靠时间语义时为 `null`；迁移前的 `unknown` 仅为兼容旧数据。`current` 表示来源描述当时状态，不构成实时证明。只有来源明确给出或能够无歧义计算时，才填写 `fact_valid_from / fact_valid_to`；不得用数据库写入时间填补未知的事实时间。

`assertion_status` 分别记录 `planned`、`possible`、`conditional`、`completed`、`cancelled`。`event_time_from / event_time_to` 只表示来源能确定的事件时间。计划的地点可以是当前项目关系，但不意味着计划已经执行。普通的“项目地在北京”“我有一本书”不强行填写事件时间。

抽取器结合来源事件与同作用域未撤销记忆，输出事实时间语义以及 `assert / replace / retract` 和目标记忆 ID。过去事实可与当前事实并存；替换时保留旧版本及来源，并在新事实有明确开始时间时结束旧事实的时间区间。旧记录中的 `unknown` 保留；重释旧数据必须以 L0 原文为依据，单独做可审计、可回滚的迁移。

查询意图和查询时间视角分别输出。时间视角只提供线索，不能在候选关联之前删去另一时间的桥接证据；过去问题允许使用失效版本。实体定位线索独立于答案目标，例如先用旧项目地定位项目，再核对当前负责人。若定位线索未匹配，不能以字符串匹配失败证明事实不存在。相似度生成候选，不负责时间裁决；证据不足时应承认无法确认。

## 相对日期解析

对 `event_time_from / event_time_to` 中与 L0 原文完全对应的相对表达，使用 JioNLP 按带时区的来源事件时间解析。仅当模型输出的是原文中可识别的同一表达、且来源事件时间带时区时执行；无法可靠解释的无效字段清空，保留原文和记忆。`fact_valid_from / fact_valid_to` 只做格式校验及无效值清空，不作相对日期解析。

例如来源发生在 `2026-09-26`（`+08:00`），“今天／明天／后天”分别对应 9 月 26／27／28 日。代码使用每条事件自己的时间基准。实现与测试见 `mnemos/core/ingestion/extractor.py`、`tests/unit/test_memory_extractor.py`。

## 原文时间粒度与重复频率

“周二上午”不自动表示“每周二上午”。抽取提示要求 `content` 与 `structured_data.value` 同时保留原文粒度；来源没有明确周期词、只涉及一个可判定星期几时，`_preserve_source_frequency` 移除模型额外补出的“每周”及相应 `recurring_schedule` 属性。来源确实写“每周”或有多个星期几而归属不明时，不作这种推断式改写。
