# 开发指南

本文保留开发入口和验证方式。系统设计见[架构设计](ARCHITECTURE.md)，分类与时间口径见[记忆规则](MEMORY_MODEL.md)，安装和运维见[使用与部署](GETTING_STARTED.md)。接口以运行中的 `/docs` 为准。

## 代码位置

- `mnemos/api/`：HTTP 接口与鉴权
- `mnemos/core/`：写入、抽取、召回、对话与治理
- `mnemos/storage/`、`alembic/`：数据模型、存储与迁移
- `mnemos/tasks/`：异步抽取与队列恢复
- `frontend-admin/`、`frontend-chat/`：两个独立前端
- `evaluation/`：基础运行器、开发集、已冻结的论文受控测试集和 Mem0 对照；见[评测说明](EVALUATION.md)
- `sdk/`：独立打包的 Python SDK

## 本地开发

先按[使用与部署](GETTING_STARTED.md)配置 `.env` 和依赖服务。后端开发依赖可用 `pip install -e ".[dev]"` 安装；两个前端分别在各自目录运行 `npm ci` 与 `npm run dev`。不要把 `.env`、运行数据或生成报告提交到仓库。

## 测试与检查

默认隔离测试只运行核心单元测试和 MCP 契约测试，不调用外部模型：

```bash
docker compose --profile test run --build --rm test
```

集成测试需要单独运行，且只能使用数据库名以 `_test` 结尾的隔离测试库：

```bash
docker compose --profile test run --build --rm test pytest tests/integration --no-cov
```

前端分别在 `frontend-admin/`、`frontend-chat/` 运行 `npm run build`。修改数据库模型时添加 Alembic 迁移；修改 API、记忆逻辑或鉴权时同步更新相关测试和文档。

默认 pytest 不收集覆盖率，也不生成覆盖率网页。需要检查覆盖率时，显式运行：

```bash
pytest tests/unit tests/mcp --cov=mnemos --cov-report=term-missing
```

仅在需要网页报告时追加 `--cov-report=html`。覆盖率数据和生成报告不提交到仓库。

优先更新已有测试；业务行为、接口、权限或持久化逻辑变化时补充必要用例。文案、样式和目录整理采用针对性检查，不为每次小改动新增测试文件或验证报告。开发说明更新到现有文档，一次性诊断脚本和试跑输出用完即清理。

论文使用固定五用户、30 题子集；父数据集及历史判定方案仍保留。结果及 AI 辅助复核范围见[评测说明](EVALUATION.md)。评测入口会读取并校验冻结协议，清理文档时不要改变这些文件的字节或移除依赖。
