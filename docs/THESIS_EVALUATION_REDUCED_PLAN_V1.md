# 修复后单轮对照评测方案 v1

2026-09-28，作者同意减少重复运行。本方案在新运行开始前单独保存，不覆盖原
`THESIS_EVALUATION_ANALYSIS_PLAN_V1.md`、原评分细则或 formal_v3 结果。

## 范围与运行顺序

- 原冻结 60 题全部保留，10 位用户、六类场景各 10 题、120 条原始消息不变。
- 六种模式各一轮，总预算 360 次查询。先执行 full 的 60 次，按原证据与回答细则
  逐题复核；四项质量门槛全部达到且无待裁决项后，继续 history_concat、vector_only、
  open_source、no_intent、no_temporal 的 300 次。
- 未达门槛时保留结果并停止后续运行，不修改题目、阈值或本轮代码。修复后的补跑
  必须另起输出目录和 run ID，不覆盖失败记录。
- 各模式独立新建隔离租户并重新回放；同一组模式固定代码、模型、提供方、配置和
  检索预算。抽取 gpt-6-sol 与 Mem0 LLM 均使用 Micu，向量提供方保持一致。
- 使用部署后的 Docker API 入口；不混用旧容器与本地新代码。运行前逐文件校验
  API、worker、queue-recovery、scheduler 的 mnemos/evaluation 源码及 API 数据集，
  校验 Mem0 包装器、模型和提供方。保存镜像、Git 基础提交、工作区文件快照和哈希。
  本方案允许有未提交修改，但精确保存运行版本；原三轮正式脚本的干净工作区要求不变。
- 原始完整 API JSON、失败、usage、延迟、来源及评审逐题理由全部保存。已有运行
  可查询和下载，不自动发起第二次 full；未知提交结果时停止，避免重复请求。

## 质量门槛与复核

评分定义完全沿用 `EVALUATION_EVIDENCE_RUBRIC_V01.md`。full 门槛为：

| 指标 | 分母 | 门槛 |
|---|---:|---:|
| 回答正确 | 60 | 至少 48 |
| 正确拒答 | 10 | 至少 8 |
| 正确来源 | 50 道有答案题 | 至少 45 |
| 旧事实误用 | 20 道冲突/更新题 | 最多 2 |

逐题记录 answer_correct、correct_source、stale_fact_used、unsupported_detail、
needs_adjudication 和理由。不能以自动关键词分数、来源 ID 命中或调用成功替代语义评分。
失败题按错误回答/来源缺失记录，并另报失败数；拒答题 correct_source 为不适用。
来源判定按原文与实际交付来源核实，跨事件事实按删除检验检查必要桥接。
全部 60 题裁决完成前不触发后续五种模式。评审文件绑定本轮 run ID、原始结果校验和
与逐题答案校验和，修改答案或混用旧评审会被拒绝。

Codex 的逐题复核明确标为 AI 预审，可用于本轮继续运行的工程门槛，不等同于独立人工
验收。独立人工判定是否完成单独记录，不虚构人工身份或一致性系数。

## 结论边界

本方案是原三轮预注册方案之后的单轮修复验证与对照，不宣称符合原三轮方案。
正式集已参与排障和修复，须公开这一点；本轮不是未见过的泛化测试。
报告配对原始计数、分场景结果、单轮延迟和实际 usage，不宣称跨轮稳定性。
如报告用户聚类区间，独立单位仍是 10 位用户，不把题目或模式视为新增独立用户。
不以单轮结果替换原正式实验结论，不仅凭点估计宣称显著优胜。
旧平台与新平台结果分别报告，不合并为同一配置的重复轮次。费用缺少可信单价时报告
“费用不可得”。360 是查询数，不包括回放抽取、向量、选择器及引用复核的模型请求。

## 执行入口

在仓库根目录运行以下命令。

```powershell
python scripts/run_thesis_reduced.py preflight --output-dir "outputs\reduced_v1"
python scripts/run_thesis_reduced.py full --output-dir "outputs\reduced_v1"
python scripts/run_thesis_reduced.py remaining --output-dir "outputs\reduced_v1"
```

remaining 必须先有与 full 原始结果匹配、完整通过门槛的 full_review.json。
status 和 collect 不启动任何运行。Docker 命令会自动查找 PATH 和用户目录的安装位置。
