# 固定五用户单轮对照评测方案 v1

2026-09-29，用户同意将本轮评测总用户数减少为五个。本方案另存，原十用户、60题数据集、原实验方案和证据评分细则均保留。

## 数据与选取

从原冻结 `mnemos-thesis-dialogues-v1.json` 的十个用户中，按 `SHA256("mnemos-thesis-five-users-v1:" + user_id)` 摘要升序选择前五个，再按用户ID排序保存。选取不读取模型输出或成功率。

固定用户为 thesis-u01、thesis-u03、thesis-u05、thesis-u06、thesis-u09。每用户完整保留12条原始消息和6道原题，总计60条原始消息、30题；简单回忆、多跳、历史时间、冲突、更新、拒答各5题。问题、用户归属、原文、时间戳、as_of、答案标注和来源标注原样复制，不新增题目或合并用户。独立子集文件为 `evaluation/datasets/mnemos-thesis-dialogues-five-users-v1.json`。

本次固定取样用于缩减对照，结果以“五用户缩减评测”报告，不等同于原60题完整验收，样本已经用于先前实验，不宣称新的未见测试集。

## 执行与复核

六种模式 full、history_concat、vector_only、open_source（Mem0）、no_intent、no_temporal 各一轮，每模式30次答题查询，合计180次。查询次数不等同于模型HTTP请求次数，抽取、意图、向量、选择、回答、复核和有限重试另行累计。

用户并发上限5；每个用户的历史和问题严格按原时间线执行。先运行 full，30题全部逐题复核完成且四项门槛均通过，才运行其余五种模式。Mem0 保留既有单操作并发限制。

各模式使用相同五用户子集、固定模型和代码快照，独立新建隔离租户与运行编号、重新回放完整选中历史。结果、已提交写入、已完成答案、累计用量及失败原始响应和诊断逐次保存。提交状态不确定时停止，不重复提交。运行前核对四服务代码、父数据集与子集哈希、模型配置及历史记录。

证据与答案判定完全沿用原 `EVALUATION_EVIDENCE_RUBRIC_V01.md`。保持原比例门槛，按缩减分母计算最小/最大整数计数：

| 指标 | 分母 | 门槛 |
|---|---:|---:|
| 回答正确 | 30 | 至少24（≥80%） |
| 正确拒答 | 5 | 至少4（≥80%） |
| 正确来源 | 25道有答案题 | 至少23（≥90%，向上取整） |
| 旧事实误用 | 10道冲突/更新题 | 最多1（≤10%） |

全部30题必须成功执行、非空回答，评审逐题绑定本轮运行编号、原始结果与答案校验和。未裁决、遗漏、重复、混用其他用户或其他运行的结果均不能触发后续模式。语义正确性不由关键词命中或来源ID命中代替。Codex 单人评审须标为AI预审，独立人工判定单独记录。

## CMD 运行方式

在仓库根目录运行，每条命令单独一行：

```bat
set "MNEMOS_EVAL_OUT=%CD%\outputs\five_users_v1_%RANDOM%_%RANDOM%"
python scripts\run_thesis_five_users.py preflight --output-dir "%MNEMOS_EVAL_OUT%"
python scripts\run_thesis_five_users.py full --output-dir "%MNEMOS_EVAL_OUT%"
```

full 完成后在同一目录完成并保存 full_review.json；通过门槛后使用同一输出目录运行：

```bat
python scripts\run_thesis_five_users.py remaining --output-dir "%MNEMOS_EVAL_OUT%"
```

`preflight`、`status`、`collect` 不启动新模型请求。原 `run_thesis_reduced.py` 默认仍为十用户60题方案；新入口默认固定五用户方案。修复后另开目录，不覆盖旧结果。
